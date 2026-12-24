"""Frozen inference blocks and character-level scoring."""
from taijiflow.config import cfg
import torch


def batch(net,data,n):
    size = (len(data)-1)//n*n
    x = data[:size].reshape(-1,n)
    y = data[1:size+1].reshape(-1,n)
    logits = torch.cat([net(part) for part in x.reshape(-1,cfg.model.large.context).split(cfg.experiment.eval_batch)])
    return x,y,logits.reshape(len(x),n,-1)


def bits(scores,y):
    return -scores.log_softmax(-1).gather(-1,y[...,None]).mean().item()/0.6931471805599453
