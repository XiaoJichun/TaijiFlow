"""Train one million-parameter model."""
import argparse
from pathlib import Path
from taijiflow.lm.models.million import make, MODELS
from taijiflow.lm.training.larger_train import fit


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('folder',type=Path)
    parser.add_argument('model',choices=MODELS)
    parser.add_argument('seed',type=int)
    args = parser.parse_args()
    fit(args.model,args.seed,args.data,args.folder,make)
