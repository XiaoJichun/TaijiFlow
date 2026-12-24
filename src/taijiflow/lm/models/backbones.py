"""Small causal character LMs. All mixers share the same residual and FFN scaffold."""
from taijiflow.config import cfg
import math
import torch
from torch import nn
import torch.nn.functional as F

SMALL = cfg.model.small
LOCAL_MIX = cfg.model.local
D, H, T = SMALL.width, SMALL.heads, SMALL.context
EXPERIMENTS = ('fixed','adaptive')
LOCAL = ('local','localpair','localdelta','wide','wide_localpair')
FLOW_LOCAL = ('decay','longconv','decay_wide','wide_decay','short','short_wide')
KINDS = ('transformer','mamba','delta','pair','product','mamba_delta','mamba_pair')


def causal(conv,x):
    return conv(F.pad(x.transpose(1,2),((conv.kernel_size[0]-1)*conv.dilation[0],0))).transpose(1,2)


class Attention(nn.Module):
    def __init__(self,dim=D,heads=H,length=T):
        super().__init__()
        self.inp = nn.Linear(dim,3*dim)
        self.out = nn.Linear(dim,dim)
        self.heads = heads
        freq = cfg.model.rotary_base**(-torch.arange(0,dim//heads,2).float()/(dim//heads))
        angle = torch.outer(torch.arange(length),freq)
        self.register_buffer('cs',angle.cos())
        self.register_buffer('sn',angle.sin())

    def rotate(self,x):
        a,b = x.chunk(2,-1)
        c,s = self.cs[:x.size(2)],self.sn[:x.size(2)]
        return torch.cat((a*c-b*s,b*c+a*s),-1)

    def forward(self,x):
        b,t,d = x.shape
        q,k,v = self.inp(x).reshape(b,t,3,self.heads,-1).permute(2,0,3,1,4)
        y = F.scaled_dot_product_attention(self.rotate(q),self.rotate(k),v,is_causal=True)
        return self.out(y.transpose(1,2).reshape(b,t,d))


class Mamba(nn.Module):
    """Mamba-1 style selective scan, PyTorch recurrence without fused kernels."""
    def __init__(self,e=cfg.model.ssm.width):
        super().__init__()
        n,r = cfg.model.ssm.state_size, cfg.model.ssm.rank
        self.splits = (r,n,n)
        self.inp = nn.Linear(D,2*e,bias=False)
        self.conv = nn.Conv1d(e,e,LOCAL_MIX.kernel,groups=e)
        self.params = nn.Linear(e,r+2*n,bias=False)
        self.dt = nn.Linear(r,e)
        self.log_a = nn.Parameter(torch.arange(1,n+1).float().log().repeat(e,1))
        self.skip = nn.Parameter(torch.ones(e))
        self.out = nn.Linear(e,D,bias=False)
        with torch.no_grad():
            dt = torch.empty(e).uniform_(math.log(cfg.model.ssm.dt_min),math.log(cfg.model.ssm.dt_max)).exp()
            self.dt.bias.copy_(dt.expm1().log())

    def forward(self,x):
        u,z = self.inp(x).chunk(2,-1)
        u = F.silu(causal(self.conv,u))
        dt,b,c = self.params(u).split(self.splits,-1)
        dt = F.softplus(self.dt(dt))
        a = (-dt[...,None]*self.log_a.exp()).exp()
        inp = (u*dt)[...,None]*b[:,:,None,:]
        state = 0
        states = []
        for decay,write in zip(a.unbind(1),inp.unbind(1)):
            state = decay*state+write
            states.append(state)
        y = (torch.stack(states,1)*c[:,:,None,:]).sum(-1)+u*self.skip
        return self.out(y*F.silu(z))


def delta_scan(q,k,v,beta,state=None,*,return_state=False):
    # For S_t = S_prev + k_t e_t^T, solve all residuals in one triangular system.
    kk = k @ k.transpose(-1,-2)
    lower = (beta*kk).tril(-1)
    residual = v if state is None else v-k@state
    errors = torch.linalg.solve_triangular(lower,beta*residual,upper=False,unitriangular=True)
    y = (q @ k.transpose(-1,-2)).tril() @ errors
    if state is not None:
        y = y+q@state
    if not return_state:
        return y
    update = k.transpose(-1,-2)@errors
    return y, update if state is None else state+update


def roles(x,kind,previous=None):
    if kind=='delta':
        return F.normalize(x,dim=-1)
    now,prev = x.chunk(2,-1)
    # Boundary is a fixed unit vector, independent of the preceding document.
    padding = torch.zeros_like(prev[:,:,:1])
    padding[...,0] = 1
    if previous is not None:
        padding = previous
    prev = torch.cat((padding,prev[:,:,:-1]),2)
    now,prev = F.normalize(now,dim=-1),F.normalize(prev,dim=-1)
    if kind=='pair':
        return torch.cat((now,prev),-1)/math.sqrt(2)
    return (now.unsqueeze(-1)*prev.unsqueeze(-2)).flatten(-2)

class Delta(nn.Module):
    def __init__(self,kind,heads=H):
        super().__init__()
        self.kind = kind
        self.heads = heads
        self.conv = nn.Conv1d(D,D,LOCAL_MIX.kernel,groups=D)
        self.width = LOCAL_MIX.product_width if kind=='product' else LOCAL_MIX.address_width
        self.qk = nn.Linear(D,heads*2*self.width)
        self.vg = nn.Linear(D,(D//H+1)*heads)
        self.out = nn.Linear(D//H*heads,D)

    def forward(self,x):
        x = F.silu(causal(self.conv,x))
        b,t,_ = x.shape
        q,k = self.qk(x).reshape(b,t,2,self.heads,self.width).permute(2,0,3,1,4)
        v,g = self.vg(x).reshape(b,t,self.heads,-1).transpose(1,2).split([D//H,1],-1)
        y = delta_scan(roles(q,self.kind),roles(k,self.kind),v,g.sigmoid())
        return self.out(y.transpose(1,2).reshape(b,t,-1))


class DecayConv(nn.Conv1d):
    """Add a truncated exponential response with a learned per-channel rate."""
    def __init__(self,width,horizon=T):
        super().__init__(width,width,LOCAL_MIX.decay_kernel,groups=width)
        if not isinstance(horizon,int) or horizon<LOCAL_MIX.decay_kernel:
            raise ValueError("decay horizon must cover the local taps")
        self.horizon = horizon
        self.log_rate = nn.Parameter(torch.linspace(LOCAL_MIX.log_rate_min,LOCAL_MIX.log_rate_max,width))
        self.gain = nn.Parameter(torch.zeros(width))

    def kernel(self):
        rate = self.log_rate.exp()[:,None,None]
        lag = torch.arange(self.horizon-1,-1,-1,device=rate.device)
        tail = self.gain[:,None,None]*(-torch.expm1(-rate))*torch.exp(-rate*lag)
        return F.pad(self.weight,(self.horizon-self.kernel_size[0],0))+tail

    def forward(self,x):
        return F.conv1d(F.pad(x,(self.horizon-self.kernel_size[0],0)),self.kernel(),self.bias,groups=self.groups)


class LocalMemory(nn.Module):
    """Keep local evidence available even when the associative read is weak."""
    def __init__(self,kind,dim=D):
        super().__init__()
        width = 2*dim if kind in ('wide','decay','longconv','short') else dim
        self.inp = nn.Linear(dim,2*width,bias=False)
        length = T if kind=='longconv' else LOCAL_MIX.wide_kernel if kind=='wide' else LOCAL_MIX.kernel
        self.conv = DecayConv(width,LOCAL_MIX.short_horizon if kind=='short' else T) if kind in ('decay','short') else nn.Conv1d(width,width,length,groups=width)
        self.out = nn.Linear(width,dim,bias=False)
        self.memory = {'localpair':'pair','localdelta':'delta'}.get(kind)
        if self.memory and dim!=D:
            raise ValueError("custom width requires a local-only mixer")
        if self.memory:
            self.address_width = LOCAL_MIX.address_width
            self.address = nn.Linear(D,H*(2*self.address_width+1))

    def forward(self,x):
        v,gate = self.inp(x).chunk(2,-1)
        v = F.silu(causal(self.conv,v))
        if self.memory:
            b,t,_ = v.shape
            q,k,g = self.address(v).reshape(b,t,H,-1).transpose(1,2).split([self.address_width,self.address_width,1],-1)
            y = delta_scan(roles(q,self.memory),roles(k,self.memory),
                           v.reshape(b,t,H,-1).transpose(1,2),g.sigmoid())
            v = v+y.transpose(1,2).reshape(b,t,D)
        return self.out(v*F.silu(gate))


class Parallel(nn.Module):
    """Matched half-width branches. Both execute even when one gate is small."""
    def __init__(self,adaptive):
        super().__init__()
        self.ssm = Mamba(e=SMALL.parallel_ssm_width)
        self.associative = Delta('pair',heads=SMALL.parallel_heads)
        # Zero initialization does not consume RNG. Both variants start at 50/50.
        self.weight = nn.Parameter(torch.zeros(D,1)) if adaptive else None

    def forward(self,x):
        gate = SMALL.mix if self.weight is None else (x @ self.weight).sigmoid()
        return torch.lerp(self.ssm(x),self.associative(x),gate)


class Block(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.mix = (LocalMemory(kind) if kind in LOCAL+FLOW_LOCAL else
                    Parallel(kind=='adaptive') if kind in EXPERIMENTS else
                    Attention() if kind=='transformer' else
                    Mamba() if kind=='mamba' else Delta(kind))
        p = sum(w.numel() for w in self.mix.parameters())
        if kind=='adaptive':
            p -= D  # Keep the same FFN as fixed to isolate the gate.
        hidden = round((SMALL.block_budget-p-D)/(2*D+1))
        self.ff = nn.Sequential(nn.LayerNorm(D),nn.Linear(D,hidden),nn.GELU(),nn.Linear(hidden,D))

    def forward(self,x):
        x = x+self.mix(self.norm(x))
        return x+self.ff(x)


def build(kind,vocab):
    if kind not in KINDS + EXPERIMENTS + LOCAL + FLOW_LOCAL:
        raise ValueError(kind)
    first,last = kind.split("_") if "_" in kind else (kind,kind)
    return nn.Sequential(nn.Embedding(vocab,D),Block(first),Block(last),
                         nn.LayerNorm(D),nn.Linear(D,vocab))


@torch.no_grad()
def fuse_decay(model):
    """Return an inference copy with the finite decay kernel materialized."""
    import copy
    if model.training:
        raise ValueError('call eval() before folding')
    result = copy.deepcopy(model)
    for layer in result.modules():
        if isinstance(layer,LocalMemory) and isinstance(layer.conv,DecayConv):
            old = layer.conv
            conv = nn.Conv1d(old.in_channels,old.out_channels,old.horizon,groups=old.groups,
                             device=old.weight.device,dtype=old.weight.dtype)
            conv.weight.copy_(old.kernel())
            conv.bias.copy_(old.bias)
            layer.conv = conv
    return result.eval().requires_grad_(False)
