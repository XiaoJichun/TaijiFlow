"""Check local documentation links, module references and package boundaries."""
import ast
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
sources = [ROOT/'src'/'taijiflow', ROOT/'tools', ROOT/'tests']
modules = {}
for base in sources:
    for path in base.rglob('*.py'):
        text = path.read_text()
        compile(text,str(path),'exec')
        if base == sources[0]:
            for node in ast.walk(ast.parse(text)):
                imports = []
                if isinstance(node,ast.ImportFrom):
                    imports = [node.module or '']
                elif isinstance(node,ast.Import):
                    imports = [alias.name for alias in node.names]
                assert not any(n.split('.')[0] in ('tools','tests') for n in imports),path
                if path.relative_to(base).parts[:2] in (('lm','models'),('lm','memory')):
                    forbidden = ('taijiflow.lm.training', 'taijiflow.lm.experiments')
                    assert not any(n.startswith(forbidden) for n in imports),path
        if path.name != '__init__.py' and path.relative_to(base).parts[0] in ('core','lm','retrieval'):
            key = path.relative_to(base).parts[0],path.stem
            assert key not in modules,(path,modules.get(key))
            modules[key] = path

docs = [ROOT/'README.md',*(ROOT/'doc').rglob('*.md')]
for doc in docs:
    text = doc.read_text()
    for target in re.findall(r'\]\(([^)#]+)',text):
        if '://' not in target:
            assert (doc.parent/target).exists(),(doc,target)
    for entry in re.findall(r'tools/run\.py (lm|retrieval|core) ([a-z0-9_]+)',text):
        assert entry in modules,(doc,entry)
print(f'Checked {len(modules)} modules and {len(docs)} documents.')
