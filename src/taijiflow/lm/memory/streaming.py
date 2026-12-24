"""Chunk inference for the two local backbones and their attention/SSM controls."""
from taijiflow.config import cfg
import torch
import torch.nn.functional as F
from taijiflow.lm.models.backbones import Attention, Mamba, LocalMemory, H, D, roles, delta_scan


def conv_step(conv,x,state):
    n = conv.kernel_size[0]-1
    x = x.transpose(1,2)
    x = torch.cat((state['conv'],x),2) if 'conv' in state else F.pad(x,(n,0))
    state['conv'] = x[:,:,x.size(2)-n:].clone()
    return F.silu(conv(x).transpose(1,2))


def fading_scan(q,k,v,beta,state,half_life):
    # S_t = decay*S_prev + k_t^T beta_t (v_t - k_t decay*S_prev).
    t = q.size(2)
    pos = torch.arange(t,device=q.device,dtype=q.dtype)
    dist = (pos[:,None]-pos).clamp_min(0)
    weights = torch.exp2(-dist/half_life)
    prior = torch.exp2(-(pos+1)/half_life)[:,None]
    kt = k.transpose(-1,-2)
    lower = (beta*(k@kt)*weights).tril(-1)
    residual = v if state is None else v-prior*(k@state)
    errors = torch.linalg.solve_triangular(lower,beta*residual,upper=False,unitriangular=True)
    y = ((q@kt)*weights).tril()@errors
    last = kt@(weights[-1,:,None]*errors)
    if state is not None:
        y = y+prior*(q@state)
        last = last+prior[-1]*state
    return y,last


def local_step(m,x,state,half_life=None):
    v,gate = m.inp(x).chunk(2,-1)
    v = conv_step(m.conv,v,state)
    if m.memory:
        b,t,_ = v.shape
        q,k,g = m.address(v).reshape(b,t,H,-1).transpose(1,2).split([m.address_width,m.address_width,1],-1)
        def address(a,key):
            result = roles(a,m.memory,state.get(key))
            if m.memory=='pair':
                state[key] = a[:,:,-1:,m.address_width//2:].clone()
            return result
        args = (address(q,'q'),address(k,'k'),v.reshape(b,t,H,-1).transpose(1,2),
                g.sigmoid(),state.get('matrix'))
        if half_life is None:
            y,state['matrix'] = delta_scan(*args,return_state=True)
        else:
            y,state['matrix'] = fading_scan(*args,half_life)
        v = v+y.transpose(1,2).reshape(b,t,D)
    return m.out(v*F.silu(gate))


def ssm_step(m,x,state):
    u,z = m.inp(x).chunk(2,-1)
    u = conv_step(m.conv,u,state)
    dt,b,c = m.params(u).split(m.splits,-1)
    dt = F.softplus(m.dt(dt))
    decay = (-dt[...,None]*m.log_a.exp()).exp()
    write = (u*dt)[...,None]*b[:,:,None,:]
    s = state.get('scan',0)
    values = []
    for a,w in zip(decay.unbind(1),write.unbind(1)):
        s = a*s+w
        values.append(s)
    state['scan'] = s
    y = (torch.stack(values,1)*c[:,:,None,:]).sum(-1)+u*m.skip
    return m.out(y*F.silu(z))


def attention_step(m,x,state,window=None,start=0):
    b,t,d = x.shape
    q,k,v = m.inp(x).reshape(b,t,3,H,-1).permute(2,0,3,1,4)
    offset = state['k'].size(2) if state else 0
    pos = torch.arange(offset,offset+t,device=x.device)
    freq = cfg.model.rotary_base**(-torch.arange(0,D//H,2,device=x.device).float()/(D//H))
    angle = torch.outer((pos-offset+start).float(),freq)
    cs,sn = angle.cos(),angle.sin()
    def rotate(a):
        u,w = a.chunk(2,-1)
        return torch.cat((u*cs-w*sn,u*sn+w*cs),-1)
    q,k = rotate(q),rotate(k)
    if offset:
        k = torch.cat((state['k'],k),2)
        v = torch.cat((state['v'],v),2)
    if window:
        state.update(k=k[:,:,-window:].clone(),v=v[:,:,-window:].clone())
    else:
        state.update(k=k,v=v if offset else v.clone())
    mask = torch.arange(offset+t,device=x.device)<=pos[:,None]
    if window:
        mask &= torch.arange(offset+t,device=x.device)>pos[:,None]-window
    y = F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
    return m.out(y.transpose(1,2).reshape(b,t,d))


class Stream:
    """One stream per batch. Call reset() when starting unrelated documents."""
    def __init__(self,model,*,half_life=None,window=None):
        if half_life is not None and half_life<=0:
            raise ValueError('half_life must be positive')
        if window is not None and window<=0:
            raise ValueError('window must be positive')
        self.half_life = half_life
        self.window = window
        self.model = model.eval()
        self.steps = [{Attention:attention_step,Mamba:ssm_step,LocalMemory:local_step}
                      [type(block.mix)] for block in model[1:3]]
        self.reset()

    def reset(self):
        self.start = 0
        self.states = [{},{}]

    def state_bytes(self):
        return sum(t.untyped_storage().nbytes() for s in self.states for t in s.values())

    @torch.inference_mode()
    def __call__(self,tokens):
        x = self.model[0](tokens)
        for i,step in enumerate(self.steps,1):
            block = self.model[i]
            extra = ((self.window,self.start) if step is attention_step else
                     (self.half_life,) if step is local_step else ())
            x = x+step(block.mix,block.norm(x),self.states[i-1],*extra)
            x = x+block.ff(x)
        self.start += tokens.size(1)
        return self.model[4](self.model[3](x))
