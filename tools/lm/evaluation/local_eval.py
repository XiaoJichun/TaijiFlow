"""Re-score matched checkpoints and time batch-one 48-character forward passes."""
from taijiflow.config import cfg
import argparse
import csv
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter

import torch

from taijiflow.lm.models.checkpoints import load_model
from taijiflow.lm.models.backbones import LOCAL, T
from taijiflow.lm.data import corpus
from taijiflow.lm.training.train import score


@torch.inference_mode()
def run(path, folder):
    torch.set_num_threads(cfg.experiment.threads)
    alphabet, _, val, test = corpus(path)
    kinds = ('transformer', 'mamba', 'pair') + LOCAL
    models = {}
    rows = {}
    for kind in kinds:
        rows[kind] = []
        for seed in range(3):
            model, chars = load_model(folder/f'{kind}-{seed}.pt')
            assert chars == alphabet
            if seed == 0:
                models[kind] = model
            params = sum(p.numel() for p in model.parameters())
            rows[kind].append([kind, seed, params, score(model,val), score(model,test)])
    blocks = test[:64*T].view(-1,1,T).unbind()
    times = {kind: [] for kind in kinds}
    for i in range(len(kinds)+1):
        for kind in kinds[i:]+kinds[:i]:
            model = models[kind]
            start = perf_counter()
            for x in blocks:
                model(x)
            ms = 1000*(perf_counter()-start)/len(blocks)
            if i:
                times[kind].append(ms)
    with open('local_runs.csv','w',newline='') as f, open('local_summary.csv','w',newline='') as g:
        raw = csv.writer(f,lineterminator='\n')
        summary = csv.writer(g,lineterminator='\n')
        raw.writerow(['kind','seed','params','val_bpc','test_bpc'])
        summary.writerow(['kind','params','val_bpc','test_bpc','sd','ppl','ms'])
        for kind, batch in rows.items():
            raw.writerows(batch)
            valid, test_scores = zip(*(r[-2:] for r in batch))
            avg = mean(test_scores)
            stats = [mean(valid), avg, stdev(test_scores), 2**avg, median(times[kind])]
            row = [kind,batch[0][2],*[round(x,6) for x in stats]]
            summary.writerow(row)
            print(row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('--folder',type=Path,default=Path(cfg.experiment.folders.training))
    args = parser.parse_args()
    run(args.data,args.folder)
