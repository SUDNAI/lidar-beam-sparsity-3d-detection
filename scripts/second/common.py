"""Shared constants, registry, projection, and I/O helpers for SECONDNet 3-seed replication."""
import os
import sys
import json
import csv
import copy
import pickle
import hashlib
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for _k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '4'

import numpy as np

# 仓库根目录：环境变量 OPENPCDET_ROOT 指向 OpenPCDet 框架源码根；未设置时回退到当前仓库父目录。
ROOT = Path(os.environ.get('OPENPCDET_ROOT', Path(__file__).resolve().parents[3]))
DATA = Path(os.environ.get('KITTI_ROOT', ROOT / 'data/kitti'))
OUT = Path(os.environ.get('SECOND_OUT', ROOT / 'output/conference_second_3seed_20261216'))
# 镜像输出目录（跨文件系统同步用），可用环境变量覆盖；留空则不镜像。
WIN_OUT = Path(os.environ.get('WIN_OUT', '')) if os.environ.get('WIN_OUT') else None
PRE = Path(os.environ.get('PREFLIGHT_OUT', ROOT / 'output/conference_preflight_20261213'))
CACHE = PRE / 'cache'
STEP5 = Path(os.environ.get('STEP5_OUT', ROOT / 'output/conference_step5_full3769_fusion_20261215'))
POST = Path(os.environ.get('POST_OUT', ROOT / 'output/posthoc_calibration_20261212'))
SEC666_S02 = Path(os.environ.get('SEC666_S02_OUT', ROOT / 'output/conference_second_seed666_20261214'))
SEC666_S1 = Path(os.environ.get('SEC666_S1_OUT', ROOT / 'output/conference_second_s1_seed666_20261214'))
# 论文草稿目录（回写图表用），可用环境变量覆盖；默认指向当前仓库 paper/。
PAPER_SCRATCH = Path(os.environ.get('PAPER_SCRATCH', Path(__file__).resolve().parents[3] / 'paper'))
PAPER_MIRROR = Path(os.environ.get('PAPER_MIRROR', PAPER_SCRATCH))

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

BASELINE_GIT_DIFF_SHA256 = '2f7330baea2fdcfe99fecf3cc043ae1f95e051e2333e7f8520b6b465174e4111'
CLASSES = ['Car', 'Pedestrian', 'Cyclist']
IOU = [0.7, 0.5, 0.5]
SEEDS = [666, 667, 668]
NEW_SEEDS = [667, 668]
ARMS = ['S0_plain', 'S1_uniform_dropout', 'S2_A2_nofilter']
RUN_ORDER = [
    (667, 'S0_plain'),
    (667, 'S1_uniform_dropout'),
    (667, 'S2_A2_nofilter'),
    (668, 'S0_plain'),
    (668, 'S1_uniform_dropout'),
    (668, 'S2_A2_nofilter'),
]
CONDITIONS = ['full_clean3769', 'lidar32', 'lidar16', 'range_decay']
CAM_VARIANTS = ['frcnn_mv3_800_fp32', 'frcnn_mv3_800_fp16', 'frcnn_mv3_320_fp32', 'ssdlite_mv3_320_fp32']
PRIMARY_CAM = 'frcnn_mv3_800_fp32'
METHODS = ['Raw', 'TempScale_OOF', 'HardVeto_2D', 'SoftFusion_2D']
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]

EXPECTED_INIT = {
    '666': '187f78c5b150ca1db3f73e04a8193d4cb0c210ce1a5605f1056a28801e7171f4',
    '667': '453a7a473b050099710e9a8d0de7bf301885d6f5b1c54899e476323acf3b127b',
    '668': '12e750cf615f534219b6e0257f6cce7d3f1e3f9a8408d82e1c27d0f210039534',
}
EXPECTED_PARAMS = 5325576


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def load(p):
    with Path(p).open('rb') as f:
        return pickle.load(f)


def dump(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f'.{os.getpid()}.tmp')
    with tmp.open('wb') as f:
        pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def atomic_json(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f'.{os.getpid()}.tmp')
    payload = json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n'
    with tmp.open('w', encoding='utf-8') as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def write_csv(p, rows):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text('', encoding='utf-8')
        return
    tmp = p.with_name(p.name + f'.{os.getpid()}.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def read_csv(p):
    with Path(p).open('r', newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def val_ids():
    return [x.strip() for x in (DATA / 'ImageSets/val.txt').read_text(encoding='utf-8').splitlines() if x.strip()]


def initial_hash(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode('utf-8'))
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def sources(names):
    return {n: sha(OUT / 'scripts' / n) for n in names}


def assert_sources(expected):
    for k, v in expected.items():
        assert sha(OUT / 'scripts' / k) == v, f'Source script modified: {k}'


def weight_path(seed, arm):
    seed = int(seed)
    if seed == 666:
        if arm == 'S1_uniform_dropout':
            return SEC666_S1 / 'training/S1_uniform_dropout/weights_epoch80.pth'
        return SEC666_S02 / f'training/{arm}/weights_epoch80.pth'
    return OUT / f'training/seed{seed}_{arm}/weights_epoch80.pth'


def prediction_path(seed, arm, condition):
    seed = int(seed)
    if seed == 666:
        if condition == 'full_clean3769':
            if arm == 'S1_uniform_dropout':
                return SEC666_S1 / 'predictions/S1_uniform_dropout/full_clean3769.pkl'
            return SEC666_S02 / f'predictions/{arm}/full_clean3769.pkl'
        return STEP5 / 'predictions' / f'second_666_{arm}_{condition}.pkl'
    return OUT / 'predictions' / f'seed{seed}_{arm}_{condition}.pkl'


def overlap_path(seed, arm, condition):
    seed = int(seed)
    if seed == 666:
        return STEP5 / 'overlaps' / f'second_666_{arm}_{condition}.pkl'
    return OUT / 'overlaps' / f'seed{seed}_{arm}_{condition}.pkl'


def freeze():
    for sub in ['scripts', 'training', 'predictions', 'overlaps', 'evaluation', 'plots', 'audit', 'logs']:
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    protocol = dict(
        experiment='conference_second_3seed_20261216',
        architecture='SECONDNet',
        base_config='cfgs/kitti_models/second.yaml',
        seeds=SEEDS,
        new_seeds=NEW_SEEDS,
        arms=ARMS,
        run_order=[f'seed{s}_{a}' for s, a in RUN_ORDER],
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
            checkpoint='atomic complete-epoch model+optimizer+wrapper+RNG; final epoch80 only',
        ),
        expected_initial_hashes=EXPECTED_INIT,
        parameter_count=EXPECTED_PARAMS,
        evaluation=dict(
            frames=3769,
            conditions=CONDITIONS,
            cam_variants=CAM_VARIANTS,
            primary_cam=PRIMARY_CAM,
            methods=METHODS,
            fp_at_r='paired per seed against same-seed same-condition S0_plain Raw score>=0.3 TP',
            temp_scale='3-fold drive-disjoint OOF clean NLL fit transferred zero-refit to all conditions',
            aggregation='3-seed sample mean and sample SD (ddof=1) across seeds 666, 667, 668',
        ),
    )
    p = OUT / 'protocol.json'
    if p.exists():
        assert json.loads(p.read_text(encoding='utf-8')) == protocol, 'Protocol mismatch!'
    else:
        atomic_json(p, protocol)
    return protocol


def read_calibration(frame):
    values = {}
    for line in (DATA / f'training/calib/{frame}.txt').read_text(encoding='utf-8').splitlines():
        if line.strip():
            key, numbers = line.split(':', 1)
            values[key] = np.fromstring(numbers, sep=' ')
    p2 = values['P2'].reshape(3, 4)
    r0 = np.eye(4)
    r0[:3, :3] = values['R0_rect'].reshape(3, 3)
    v2c = np.eye(4)
    v2c[:3, :] = values['Tr_velo_to_cam'].reshape(3, 4)
    return p2, r0, v2c


def corners_and_projection(boxes, frame, shape):
    from pcdet.utils import box_utils
    n = len(boxes)
    if n == 0:
        return np.zeros((0, 4), dtype=np.float64), np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)
    corners = box_utils.boxes_to_corners_3d(np.ascontiguousarray(boxes, dtype=np.float32)).astype(np.float64)
    p2, r0, v2c = read_calibration(frame)
    flat = np.c_[corners.reshape(-1, 3), np.ones(n * 8)]
    rect = (r0 @ v2c @ flat.T).T.reshape(n, 8, 4)
    bboxes = np.zeros((n, 4), dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    near = np.zeros(n, dtype=bool)
    h, w = int(shape[0]), int(shape[1])
    for j, pts in enumerate(rect):
        front = pts[:, 2] >= 0.1
        near[j] = not np.all(front)
        if not np.any(front):
            continue
        if np.all(front):
            visible = pts
        else:
            vis_list = list(pts[front])
            for a, b in EDGES:
                if front[a] != front[b]:
                    t = (0.1 - pts[a, 2]) / (pts[b, 2] - pts[a, 2])
                    vis_list.append(pts[a] + t * (pts[b] - pts[a]))
            visible = np.asarray(vis_list)
        q = (p2 @ visible.T).T
        q = q[q[:, 2] > 0.001]
        if not len(q):
            continue
        pixels = q[:, :2] / q[:, 2:3]
        bb = np.r_[pixels.min(0), pixels.max(0)]
        bb[[0, 2]] = np.clip(bb[[0, 2]], 0, w - 1)
        bb[[1, 3]] = np.clip(bb[[1, 3]], 0, h - 1)
        bboxes[j] = bb
        valid[j] = (bb[2] > bb[0]) and (bb[3] > bb[1])
    return bboxes, valid, near


def box_iou(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), dtype=np.float64)
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.maximum(hi - lo, 0.0).prod(2)
    area_a = np.maximum(a[:, 2:] - a[:, :2], 0.0).prod(1)
    area_b = np.maximum(b[:, 2:] - b[:, :2], 0.0).prod(1)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)


def mapped_detections(raw):
    boxes = np.asarray(raw['boxes'], dtype=np.float64)
    scores = np.asarray(raw['scores'], dtype=np.float64)
    labels = np.asarray(raw['labels'])
    people = np.flatnonzero(labels == 1)
    bikes = np.flatnonzero(labels == 2)
    cars = np.flatnonzero(labels == 3)
    candidates = []
    for p in people:
        for b in bikes:
            pb = boxes[p]
            bb = boxes[b]
            pc = (pb[:2] + pb[2:]) * 0.5
            bc = (bb[:2] + bb[2:]) * 0.5
            inter = np.maximum(np.minimum(pb[2:], bb[2:]) - np.maximum(pb[:2], bb[:2]), 0.0).prod()
            min_area = max(min(float(np.prod(pb[2:] - pb[:2])), float(np.prod(bb[2:] - bb[:2]))), 1e-12)
            overlap = inter / min_area
            if pc[1] <= bc[1] and abs(pc[0] - bc[0]) <= 0.75 * (bb[2] - bb[0]) and overlap >= 0.05:
                candidates.append((float(np.sqrt(scores[p] * scores[b])), float(overlap), int(p), int(b)))
    candidates.sort(key=lambda v: (-v[0], -v[1], v[2], v[3]))
    pairs = []
    used_p = set()
    used_b = set()
    for s, _ov, p, b in candidates:
        if p in used_p or b in used_b:
            continue
        used_p.add(p)
        used_b.add(b)
        pairs.append((s, p, b))
    result = {cls: dict(boxes=[], scores=[]) for cls in CLASSES}
    for c in cars:
        result['Car']['boxes'].append(boxes[c])
        result['Car']['scores'].append(scores[c])
    for p in people:
        result['Pedestrian']['boxes'].append(boxes[p])
        result['Pedestrian']['scores'].append(scores[p] * (0.25 if p in used_p else 1.0))
    for s, p, b in pairs:
        result['Cyclist']['boxes'].append(np.r_[np.minimum(boxes[p, :2], boxes[b, :2]), np.maximum(boxes[p, 2:], boxes[b, 2:])])
        result['Cyclist']['scores'].append(s)
    for v in result.values():
        v['boxes'] = np.asarray(v['boxes'], dtype=np.float64).reshape(-1, 4)
        v['scores'] = np.asarray(v['scores'], dtype=np.float64)
    return result


def associate_from_projected(pred_names, proj_boxes, valid, mapped):
    n = len(pred_names)
    iou = np.zeros(n, dtype=np.float64)
    img_score = np.zeros(n, dtype=np.float64)
    if n == 0:
        return iou, img_score, np.zeros(0, dtype=np.float64), np.full(0, 0.25, dtype=np.float64)
    for cls in CLASSES:
        ids = np.flatnonzero((pred_names == cls) & valid)
        d = mapped[cls]
        if not len(ids) or not len(d['boxes']):
            continue
        overlap = box_iou(proj_boxes[ids], d['boxes'])
        d_scores = d['scores']
        for r, j in enumerate(ids):
            row_ov = overlap[r]
            mx = row_ov.max()
            if mx <= 0.0:
                continue
            choices = np.flatnonzero(row_ov == mx)
            if len(choices) == 1:
                k = int(choices[0])
            else:
                k = int(max(choices, key=lambda idx: (d_scores[idx], -idx)))
            iou[j] = mx
            img_score[j] = d_scores[k]
    evidence = iou * img_score
    factor = 0.25 + 0.75 * evidence
    return iou, img_score, evidence, factor