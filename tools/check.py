"""Run the offline regression suite without training or writing benchmarks."""
from taijiflow.config import cfg
from concurrent.futures import ThreadPoolExecutor
import argparse
import os
from pathlib import Path
import subprocess
import sys

SUITE = {
    'core': 'composition constrained continual lazy_memory verify',
    'lm': ('config_check demo check check_continual check_fast check_recall check_stream adaptive_check '
           'compact_check credit_check dual_check hybrid_check long_check million_check '
           'parameter_check replay_check selection_check sequential_check transfer_check '
           'smooth_check horizon_check'),
    'retrieval': ('demo active_check address_check budget_check dynamic_check edit_check '
                  'fact_check noisy_check packed_check query_check strong_check pair_memory'),
}


def check(job):
    domain,name = job
    run = Path(__file__).with_name('run.py').resolve()
    result = subprocess.run([sys.executable,'-B',str(run),domain,name],
                            env={**os.environ,'OMP_NUM_THREADS':'1'},
                            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    print(domain,name,'FAILED' if result.returncode else 'passed',flush=True)
    if result.returncode:
        print(result.stdout)
    return result.returncode == 0


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=cfg.experiment.check_workers)
    parser.add_argument('--domain',choices=SUITE)
    args = parser.parse_args()
    subprocess.run([sys.executable,"-B",str(Path(__file__).resolve().parents[1]/"tests"/"layout.py")],check=True)
    jobs = [(d,name) for d,items in SUITE.items() if args.domain in (None,d)
            for name in items.split()]
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(check,jobs))
    print(f'{sum(results)}/{len(results)} passed')
    sys.exit(0 if all(results) else 1)
