"""Holdout comparison of follow-up scheduling on identical feedback streams."""
from tools.retrieval.evaluation.verify_eval import run

if __name__=='__main__':
    run(output='focus_summary.csv',methods=('active','verify','focus'),seeds=range(400,410))
