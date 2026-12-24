"""Load YAML once per process. User overrides are partial, typed mappings."""
import math
import os
from pathlib import Path
import sysconfig
from types import SimpleNamespace

import yaml

FILES = ('core', 'model', 'training', 'memory', 'continual', 'retrieval', 'experiment', 'recall')
_source = Path(__file__).resolve().parents[1]
DEFAULT_DIR = (_source / 'config' if (_source.parent / 'pyproject.toml').is_file()
               else Path(sysconfig.get_path('data')) / 'share/taijiflow/config')


class _Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value):
            raise ValueError(f'duplicate YAML key near {node.start_mark}')
        return result


def _read(path):
    with path.open(encoding='utf8') as f:
        data = yaml.load(f, Loader=_Loader)
    if not isinstance(data, dict):
        raise ValueError(f'{path}: expected a YAML mapping')
    return data


def _merge(default, value, path):
    if isinstance(default, dict) and isinstance(value, dict):
        for key, val in value.items():
            if key not in default:
                raise ValueError(f'unknown configuration: {path}{key}')
            default[key] = _merge(default[key], val, f'{path}{key}.')
    elif isinstance(default, list) and isinstance(value, list) and value:
        return [_merge(default[0], v, path) for v in value]
    elif type(default) is float and type(value) in (float, int):
        return float(value)
    elif type(default) is type(value) and not isinstance(default, (dict, list)):
        return value
    else:
        raise ValueError(f'{path.rstrip(".")}: expected {type(default).__name__}')
    return default


def _namespace(data, prefix=''):
    if isinstance(data, dict):
        return SimpleNamespace(**{k: _namespace(v, prefix+k+'.') for k,v in data.items()})
    if isinstance(data, list):
        if not data:
            raise ValueError(f'{prefix} cannot be empty')
        return tuple(_namespace(x, prefix) for x in data)
    if type(data) is int:
        key = prefix.split('.')[-2]
        minimum = 0 if key in ('seed', 'seeds', 'warmup', 'replay_windows') or key.endswith('seed_offset') else 1
        if data < minimum:
            raise ValueError(f'{prefix.rstrip(".")} must be >= {minimum}')
    if isinstance(data, float) and not math.isfinite(data):
        raise ValueError(f'{prefix} must be finite')
    return data


def _values(override=None):
    data = {name: _read(DEFAULT_DIR / f'{name}.yaml') for name in FILES}
    if override:
        _merge(data, _read(Path(override)), '')
    return data


def _validate(c):
    model, t, m, r = c.model, c.training, c.memory, c.retrieval
    for width,heads in ((model.small.width,model.small.heads),
                        (model.large.width,model.large.heads),
                        (model.million.width,model.large.heads)):
        if width % (2*heads):
            raise ValueError('model width must be divisible by twice the head count')
    if len(model.million.dilation)!=2 or min(model.local.short_horizon,model.small.context)<model.local.decay_kernel:
        raise ValueError('invalid dilation count or convolution horizon')
    if model.local.address_width%2 or model.local.product_width%2:
        raise ValueError('address and product widths must be even')
    if not 0 < model.ssm.dt_min < model.ssm.dt_max or not 0 <= model.small.mix <= 1:
        raise ValueError('invalid SSM time range or branch mix')
    if not 0 < t.train_fraction < t.validation_end < 1 or not 0 <= t.cosine_floor <= 1:
        raise ValueError('invalid corpus split or cosine floor')
    if m.feedback_reset % model.large.context or m.memory_reset % m.feedback_reset:
        raise ValueError('reset lengths must be multiples of the preceding window')
    if not 0 < m.fast_half_life < m.slow_half_life or not 0 < m.low_probability < 1:
        raise ValueError('invalid feedback half-lives or probability threshold')
    if not 0 < m.probability_floor < 1 or c.continual.replay_windows >= c.continual.batch_size:
        raise ValueError('invalid probability floor or replay window count')
    if r.eval_examples % r.batch_size or not 0 <= r.prior_mix <= 1:
        raise ValueError('invalid retrieval batch size or prior mix')
    recall = c.recall
    if recall.spacing < 5 or 2*recall.spacing > recall.prefill or recall.prefill % recall.busy_repeats:
        raise ValueError('invalid recall spacing, prefill or busy_repeats')
    if any(v <= 0 for v in (t.lr, t.clip_norm, t.feedback.lr, r.lr, r.pair_lr, m.calibration.optimizer_lr)):
        raise ValueError('learning rates and clipping thresholds must be positive')
    if t.weight_decay < 0 or m.recall_limit < max(m.recall_lengths):
        raise ValueError('invalid weight decay or recall limit')
    if not set(c.experiment.models) <= {'wide','transformer'}:
        raise ValueError('experiment.models supports wide and transformer')
    if not 0 <= r.error_rate < 1 or not 0.5 < r.confidence < 1:
        raise ValueError('invalid retrieval error rate or confidence')
    if not 0 <= r.retention <= 1 or not 0 <= r.answer_missing_rate <= 1:
        raise ValueError('invalid retrieval retention or missing rate')
    merge = c.continual.merge
    if not 0 <= merge.center - merge.radius <= merge.center + merge.radius <= 1:
        raise ValueError('continual.merge range must lie in [0, 1]')
    if m.table_bytes < 16384 or m.table_bytes % 4:
        raise ValueError('memory.table_bytes must be at least 16384 and divisible by four')
    p = m.protection
    for bits, states in ((26, p.local26+1), (27, p.hybrid+1), (28, p.bounded28+1),
                         (29, p.tier29+p.tier29_grace+2)):
        width = (m.table_bytes - 5) * 8 // bits + 1
        radix = (274624 // width + 1) * 65 + 1
        if states * radix**2 > 1 << bits:
            raise ValueError(f'memory.protection exceeds {bits}-bit encoding capacity')


def load_config(override=None):
    config = _namespace(_values(override))
    _validate(config)
    return config


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Validate and print merged YAML settings.')
    parser.add_argument('--config', default=os.environ.get('TAIJIFLOW_CONFIG'))
    parser.add_argument('--section', choices=FILES)
    args = parser.parse_args()
    values = _values(args.config)
    _validate(_namespace(values))
    print(yaml.safe_dump(values[args.section] if args.section else values,
                         sort_keys=False, allow_unicode=True), end='')
else:
    cfg = load_config(os.environ.get('TAIJIFLOW_CONFIG'))
