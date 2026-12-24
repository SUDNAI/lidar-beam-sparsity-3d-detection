import os, sys, json, csv, pickle, hashlib, copy, ast, time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '4'

# 仓库根目录：环境变量 OPENPCDET_ROOT 指向 OpenPCDet 框架源码根；未设置时回退到当前仓库父目录。
ROOT = Path(os.environ.get('OPENPCDET_ROOT', Path(__file__).resolve().parents[3]))
# 各实验输出目录可用环境变量覆盖，默认放在框架根的 output/ 下。
OUT = Path(os.environ.get('PP_OUT', ROOT / 'output/conference_pp_a2_3seed_20261215'))
PP666 = Path(os.environ.get('PP666_OUT', ROOT / 'output/conference_pp_ignore_seed666_20261213'))
PRE = Path(os.environ.get('PREFLIGHT_OUT', ROOT / 'output/conference_preflight_20261213'))
CACHE = PRE / 'cache'
DATA = Path(os.environ.get('KITTI_ROOT', ROOT / 'data/kitti'))
BASE = Path(os.environ.get('BASE_OUT', ROOT / 'output/paired_replications_20261211'))
POST = Path(os.environ.get('POST_OUT', ROOT / 'output/posthoc_calibration_20261212'))
PHYS = Path(os.environ.get('PHYS_OUT', ROOT / 'output/physical_sparsity_eval_20261212'))

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

import numpy as np

CLASSES = ['Car', 'Pedestrian', 'Cyclist']
IOU = [0.7, 0.5, 0.5]
SEEDS = [666, 667, 668]
NEW_SEEDS = [667, 668]
ARMS = ['plain', 'uniform_dropout', 'A2_nofilter']
EXPECTED_INIT = {
    666: '7d165ef45aacc6bf5ce5ae2d7ef1312023e81d66c5be402cad51c0daf4eb4a9e',
    667: '880c54ad3c0bcced094f7bfbf5bda89904f2b64f1f2ef4107137894e04814b48',
    668: '94f1002846516bb4e8c2faff8f000970a37bef446796a78eb103a71c64382860',
}
EXPECTED_PARAMS = 4834888

CONDITIONS = [
    'full_clean3769',
    'lidar64',
    'uniform25_17',
    'uniform25_29',
    'uniform25_43',
    'lidar32',
    'lidar16',
    'range_decay',
]

GROUPS = {
    'full_clean3769': ['full_clean3769'],
    'lidar64_fixed500': ['lidar64'],
    'uniform25_fixed500': ['uniform25_17', 'uniform25_29', 'uniform25_43'],
    'lidar32_fixed500': ['lidar32'],
    'lidar16_fixed500': ['lidar16'],
    'range_decay_fixed500': ['range_decay'],
}


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def load(p):
    with Path(p).open('rb') as f:
        return pickle.load(f)


def atomic_json(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + f'.{os.getpid()}.tmp')
    payload = json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n'
    with temp.open('w', encoding='utf-8') as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, p)


write_json = atomic_json


def dump(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + f'.{os.getpid()}.tmp')
    with temp.open('wb') as f:
        pickle.dump(value, f, pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, p)


def write_csv(p, rows):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(p):
    return list(csv.DictReader(Path(p).open(encoding='utf-8')))


def initial_hash(model):
    h = hashlib.sha256()
    for n, v in model.state_dict().items():
        h.update(n.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def recover_function():
    p = PHYS / 'scripts/physical_common.py'
    node = next(
        n for n in ast.parse(p.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == 'recover_rings'
    )
    ns = {'np': np}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(p), 'exec'), ns)
    return ns['recover_rings']


recover_rings = recover_function()


def ids500():
    return json.loads((BASE / 'seed666/plain_sparse500/manifest.json').read_text())['frame_ids']


def sources(names):
    return {name: sha(OUT / 'scripts' / name) for name in names}


def assert_sources(record):
    for name, h in record.items():
        assert sha(OUT / 'scripts' / name) == h, ('Frozen source changed', name)


def prediction_path(seed, arm, condition):
    assert seed in SEEDS and arm in ARMS, (seed, arm)
    if arm in ('plain', 'uniform_dropout'):
        old_arm = 'plain' if arm == 'plain' else 'dropout'
        p = BASE / f'seed{seed}'
        if condition == 'full_clean3769':
            return p / (old_arm + '_full_clean_result.pkl')
        if condition == 'lidar64':
            return p / (old_arm + '_sparse500/keep_100_seed_0.pkl')
        if condition.startswith('uniform25_'):
            return p / (old_arm + '_sparse500/keep_025_seed_' + condition.split('_')[-1] + '.pkl')
        return PHYS / 'predictions' / f'seed{seed}_{old_arm}_{condition}.pkl'
    if seed == 666:
        return PP666 / 'predictions/A2_nofilter' / (condition + '.pkl')
    return OUT / 'predictions' / f'seed{seed}_A2_nofilter' / (condition + '.pkl')


def overlap_cache_path(seed, arm, condition):
    assert seed in SEEDS and arm in ARMS, (seed, arm)
    if arm in ('plain', 'uniform_dropout'):
        old_arm = 'plain' if arm == 'plain' else 'dropout'
        if condition == 'full_clean3769':
            return POST / 'features' / f'{seed}_{old_arm}_clean.pkl'
        if condition.startswith('uniform25_'):
            return POST / 'features' / f'{seed}_{old_arm}_keep_025_seed_{condition.split("_")[-1]}.pkl'
        return PHYS / 'features' / f'seed{seed}_{old_arm}_{condition}.pkl'
    if seed == 666:
        return PP666 / 'evaluation/overlaps' / f'A2_nofilter_{condition}.pkl'
    return OUT / 'evaluation/overlaps' / f'seed{seed}_A2_nofilter_{condition}.pkl'


def weight_path(seed, arm):
    assert seed in SEEDS and arm in ARMS, (seed, arm)
    if arm in ('plain', 'uniform_dropout'):
        old_arm = 'plain' if arm == 'plain' else 'dropout'
        return BASE / f'seed{seed}' / (old_arm + '_epoch80_weights.pth')
    if seed == 666:
        return PP666 / 'training/A2_nofilter/weights_epoch80.pth'
    return OUT / 'training' / f'seed{seed}_A2_nofilter' / 'weights_epoch80.pth'


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    pp666_proto = json.loads((PP666 / 'protocol.json').read_text())
    p = dict(
        experiment='conference_pp_a2_3seed_20261215_v1',
        architecture='PointPillar',
        base_config='cfgs/kitti_models/pointpillar.yaml',
        authorization='Train PointPillars A2_nofilter for seeds 667 and 668 only; evaluate 3-seed symmetric matrix (666/667/668 x {plain, uniform_dropout, A2_nofilter})',
        pp666_protocol_sha256=sha(PP666 / 'protocol.json'),
        seeds=SEEDS,
        new_seeds=NEW_SEEDS,
        arms=ARMS,
        training=dict(
            epochs=80,
            updates_per_epoch=928,
            total_updates=74240,
            batch_size=4,
            workers=4,
            precision='FP32',
            optimizer='adam_onecycle',
            peak_lr=0.003,
            grad_norm_clip=10.0,
            checkpoint='atomic complete-epoch model+optimizer+RNG; incomplete epoch rolls back; final epoch80 only',
        ),
        augmentation=pp666_proto['augmentation']['sampling'],
        ring=pp666_proto['augmentation']['ring'],
        database=pp666_proto['augmentation']['database'],
        cache=dict(path=str(CACHE), reuse_only=True),
        expected_initial_hashes={str(k): v for k, v in EXPECTED_INIT.items()},
        parameter_count=EXPECTED_PARAMS,
        evaluation=dict(
            seeds=SEEDS,
            arms=ARMS,
            groups=GROUPS,
            conditions=CONDITIONS,
            KittiDataset='original stock class, original pointpillar.yaml, training=False; only instance get_lidar input provider applies frozen raw masks; no GT filter/ring channel; batch=4/workers=2',
            metrics='KITTI Moderate 3D AP_R40 .7/.5/.5; Raw scores; fixed score>=.3 counts; 3-seed sample mean +- SD (ddof=1)',
            reference='same-seed, same-condition plain epoch80 score>=.3 TP/fixed-valid-GT; minimum FP over exact saved-score events; unreachable=N/A (mean/SD only if all 3 seeds reachable)',
            selection='only final epoch80, no validation-based checkpoint selection',
        ),
        frozen_gates=dict(
            clean='All classes full_clean3769 3-seed mean A2_nofilter AP >= plain AP - 0.5pp',
            uniform25='All classes uniform25_fixed500 3-seed mean A2_nofilter AP >= uniform_dropout AP - 1.0pp',
            lidar16='lidar16_fixed500 3-seed mean A2_nofilter - uniform_dropout: Car >= +2.0pp (>=2/3 seeds), Pedestrian >= +1.0pp (>=2/3 seeds), Cyclist >= +3.0pp (>=2/3 seeds)',
        ),
        stop='Stop after report, verification, and Windows mirror; Step 5 requires a later user decision',
        limitations=[
            '3 training seeds provide sample SD rather than asymptotic confidence intervals',
            'previously examined development 3769/500 KITTI val split, not a fresh blind test',
            'donor ring IDs under DB placement are not receiver-view ray tracing',
        ],
    )
    file = OUT / 'protocol.json'
    if file.exists():
        assert json.loads(file.read_text()) == p
    else:
        atomic_json(file, p)
    return p