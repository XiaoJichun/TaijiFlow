"""Run a named experiment from the checkout, keeping outputs out of src."""
import argparse
from pathlib import Path
import runpy
import sys
import os

ROOT = Path(__file__).resolve().parents[1]


def catalog(domain):
    modules = {}
    for base in (ROOT/'src', ROOT):
        packages = ('taijiflow',) if base != ROOT else ('tools','tests')
        for package in packages:
            for path in (base/package/domain).rglob('*.py'):
                if path.name.startswith('_'):
                    continue
                if package == 'taijiflow' and '__main__' not in path.read_text():
                    continue
                if path.stem in modules:
                    raise ValueError(f'duplicate entry {path.stem}')
                modules[path.stem] = '.'.join(path.relative_to(base).with_suffix('').parts)
    if domain == 'lm':
        # Keep established training commands independent of library filenames.
        modules['million'] = modules['million_train']
        modules['dual_state'] = modules['feedback_train']
    return modules


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='partial YAML override, relative to caller')
    parser.add_argument('domain',choices=('core','lm','retrieval'))
    parser.add_argument('name',nargs='?')
    parser.add_argument('args',nargs=argparse.REMAINDER)
    args = parser.parse_args()
    override = args.config or os.environ.get('TAIJIFLOW_CONFIG')
    if override:
        os.environ['TAIJIFLOW_CONFIG'] = str(Path(override).expanduser().resolve(strict=True))
    modules = catalog(args.domain)
    if not args.name:
        for name,module in sorted(modules.items()):
            print(f'{name:24} {module}')
        return
    if args.name not in modules:
        parser.error(f'unknown entry {args.name}')
    sys.path[:0] = [str(ROOT/'src'),str(ROOT)]
    output = ROOT/'results'/args.domain
    output.mkdir(parents=True,exist_ok=True)
    os.chdir(output)
    sys.argv = [args.name,*args.args]
    runpy.run_module(modules[args.name],run_name='__main__',alter_sys=True)


if __name__ == '__main__':
    main()
