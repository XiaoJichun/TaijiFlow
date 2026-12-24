"""Shared command line and safe result publication for paired LM trials."""
from taijiflow.config import cfg
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile


def run_paired(evaluate, filename, columns):
    parser = argparse.ArgumentParser()
    for name in ('data', 'archive', 'folder'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--workers', type=int, default=cfg.experiment.workers)
    parser.add_argument('--output', type=Path, default=Path(filename))
    args = parser.parse_args()
    jobs = [(args.data, args.archive, args.folder, model, seed)
            for model in ('wide', 'transformer') for seed in cfg.experiment.seeds]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Preserve published measurements if a worker fails or the run is interrupted.
    with NamedTemporaryFile('w', dir=args.output.parent, suffix='.tmp',
                            newline='', delete=False) as stream:
        pending = Path(stream.name)
        try:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(columns.split())
            with ProcessPoolExecutor(args.workers) as pool:
                for rows in pool.map(evaluate, jobs):
                    writer.writerows(rows)
        except BaseException:
            stream.close()
            pending.unlink(missing_ok=True)
            raise
    pending.replace(args.output)
