"""Equal weight per book and seed."""
import csv
from statistics import mean


def load(name):
    with open(name+'.csv') as f:
        return list(csv.DictReader(f))


def report():
    scores = load('shared_results')
    times = load('shared_times')
    assert len(scores)==63 and len(times)==9
    for name in ('full','last','layers'):
        runtime = [r for r in times if r['mode']==name]
        print(name,runtime[0]['extra_parameters'],round(mean(float(r['ms_3072']) for r in runtime),3))
        for source in (True,False):
            selected = [r for r in scores if r['mode']==name and (r['book']=='shakespeare')==source]
            assert len(selected)==(3 if source else 18)
            print('source' if source else 'transfer',
                  *[round(mean(float(r[key]) for r in selected),6) for key in ('base','updated','combined')],
                  'wins over base',sum(float(r['combined'])<float(r['base']) for r in selected))


if __name__=='__main__':
    report()
