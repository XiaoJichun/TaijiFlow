"""Aggregate edit trials and rerun previous retrieval suites without retraining."""
import csv
from collections import Counter
from taijiflow.retrieval.memory.edit_memory import EditMemory
from tools.retrieval.evaluation.fact_eval import stream,EXTRA,EXTRA_ASK


def report():
    totals = {}
    with open('edit_results.csv') as f:
        for row in csv.DictReader(f):
            s = totals.setdefault((row['method'],row['split']),Counter())
            for key in ('correct','questions','wrong_delete','other_changes'):
                s[key] += int(row[key])
    with open('edit_summary.csv','w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['method','split','correct','questions','accuracy','wrong_delete','other_changes'])
        for (method,split),s in totals.items():
            row = [method,split,s['correct'],s['questions'],round(s['correct']/s['questions'],6),
                   s['wrong_delete'],s['other_changes']]
            out.writerow(row)
            print(row)
    for label,options,offset in [('development',(),0),('extra',(EXTRA,EXTRA_ASK),800)]:
        total = correct = 0
        for seed in range(8):
            m = EditMemory()
            for line,question,target,_ in stream(seed+offset,*options):
                if line:
                    m.add(line)
                correct += m.ask(question)==target
                total += 1
        print(label,correct,total)
        assert correct==total


if __name__=='__main__':
    report()
