"""Paired trials with previously unused streams."""
from tools.retrieval.evaluation.verify_eval import run

if __name__=='__main__':
    run(output='burst_summary.csv',methods=('focus','burst'),seeds=range(500,510))
