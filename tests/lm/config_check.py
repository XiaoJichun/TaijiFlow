"""Check partial YAML overrides, invalid settings and process-level propagation."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from taijiflow.config import load_config


def main():
    baseline = load_config()
    with TemporaryDirectory() as directory:
        path = Path(directory) / 'override.yaml'
        path.write_text('training: {small: {steps: 3}}\nmemory: {table_bytes: 32768}\n')
        test = load_config(path)
        assert test.training.small.steps == 3
        assert test.training.small.batch_size == baseline.training.small.batch_size
        assert load_config() == baseline
        subprocess.run([sys.executable, '-c',
                        'from taijiflow.lm.memory.compact_address import memory_for; '
                        'assert len(memory_for("bounded28").entries) == 32768'],
                       env={**os.environ, 'TAIJIFLOW_CONFIG': str(path)}, check=True)
        for invalid in ('training: {lrr: 1}', 'training: {lr: 1, lr: 2}',
                        'training: {small: {steps: true}}', 'model: {small: {width: 31}}',
                        'memory: {fast_half_life: 900, slow_half_life: 100}',
                        'memory: {table_bytes: 16385}', 'memory: {protection: {hybrid: 999}}'):
            path.write_text(invalid)
            try:
                load_config(path)
            except ValueError:
                continue
            raise AssertionError(invalid)


if __name__ == '__main__':
    main()
