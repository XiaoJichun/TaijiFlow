"""Check folding and time complete 16x48 next-character batches."""
from taijiflow.config import cfg
import csv
from pathlib import Path
from statistics import median
from time import perf_counter
import argparse
from taijiflow.lm.models.backbones import torch,build,fuse_decay,T
from taijiflow.lm.data import corpus
from taijiflow.lm.training.train import score


@torch.inference_mode()
def run(folder,data,scales=False,confirm=False):
    chars,_,_,test = corpus(data)
    batches = test[:16*T*20].view(20,16,T).unbind()
    kinds = (('wide','decay','wide_decay','decay_wide','short','short_wide') if scales else
             ('wide','longconv','transformer','decay'))
    if confirm:
        kinds = ('decay','short_wide','wide','transformer')
    for seed in (range(3,6) if confirm else range(3)):
        for kind in kinds:
            base = folder/f'{kind}-{seed}'
            saved = torch.load(base.with_suffix('.pt'),weights_only=True)
            assert chars==saved['chars']
            net = build(kind,len(chars))
            net.load_state_dict(saved['weights'])
            net.eval()
            row = base.with_suffix('.csv').read_text().strip().split(',')
            models = [(kind,net)]
            if scales or confirm:
                fused = fuse_decay(net)
                for x in batches:
                    torch.testing.assert_close(net(x),fused(x))
                models = [(kind,fused)]
            elif kind=='decay':
                folded = fuse_decay(net)
                for x in batches:
                    torch.testing.assert_close(net(x),folded(x))
                models.append(('fused',folded))
                import copy
                disabled = copy.deepcopy(net)
                for block in disabled[1:3]:
                    block.mix.conv.gain.zero_()
                models.append(('disabled',disabled))
            for name,model in models:
                bpc = score(model,test)
                if name!='disabled':
                    assert abs(bpc-float(row[7]))<1e-5
                times = []
                for _ in range(7):
                    start = perf_counter()
                    for x in batches:
                        model(x)
                    times.append(1000*(perf_counter()-start)/len(batches))
                yield [name,seed,row[4],row[5],row[6] if name!='disabled' else '',round(bpc,6),round(2**bpc,5),round(median(times),4)]


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('folder',type=Path)
    tests = p.add_mutually_exclusive_group()
    tests.add_argument('--confirm',action='store_true',help='evaluate fresh seeds 3 to 5')
    tests.add_argument('--scales',action='store_true',help='compare folded temporal scales')
    args = p.parse_args()
    torch.set_num_threads(cfg.experiment.threads)
    rows = list(run(args.folder,args.data,args.scales,args.confirm))
    output = 'scale_confirm.csv' if args.confirm else 'scale_results.csv' if args.scales else 'decay_results.csv'
    with open(output,'w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('model seed train_params train_s val_bpc test_bpc ppl ms_batch'.split())
        writer.writerows(rows)
