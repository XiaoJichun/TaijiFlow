"""Check block isolation, overlapping occurrences and prefix causality."""
from taijiflow.lm.experiments.long_eval import torch,make,KINDS,evidence,blend
from taijiflow.lm.models.backbones import fuse_decay

torch.set_num_threads(1)
torch.manual_seed(97)
with torch.inference_mode():
    x = torch.randint(4,(3,512))
    x[1,:35] = 0
    for kind in KINDS:
        model = fuse_decay(make(kind,65).eval())
        y = model(x)
        for n in (128,256):
            torch.testing.assert_close(model(x[:,:n]),y[:,:n],atol=2e-5,rtol=1e-5)
    probs = torch.randn(3,512,4).softmax(-1)
    result = blend(probs,evidence(x),8)
    torch.testing.assert_close(result.sum(-1),torch.ones_like(x,dtype=torch.float))
    for n in (1,3,4,12,32,128,256):
        prefix = blend(probs[:,:n],evidence(x[:,:n]),8)
        torch.testing.assert_close(prefix,result[:,:n])
    for i,tokens in enumerate(x.tolist()):
        for j in range(512):
            counts = probs[i,j]*8
            for n in range(3,min(12,j+1)+1):
                # Each match length adds one, equivalent to longest minus two.
                for end in range(n,j+1):
                    if tokens[end-n:end]==tokens[j+1-n:j+1]:
                        counts[tokens[end]] += 1
            torch.testing.assert_close(counts/counts.sum(),result[i,j])
print('Causality, normalization and reference counts passed.')
