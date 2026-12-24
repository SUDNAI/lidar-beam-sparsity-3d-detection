"""Stock KittiDataset 3D inference on full 3,769 frames for 6 new SECONDNet models x 4 conditions."""
from common import *
import argparse
import logging
import types
import torch
from torch.utils.data import DataLoader
from easydict import EasyDict
from pcdet.config import cfg_from_yaml_file
from pcdet.datasets.kitti.kitti_dataset import KittiDataset
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils


def input_provider(self, idx):
    raw = KittiDataset.get_lidar(self, idx)
    condition = self.evaluation_condition
    if condition == 'full_clean3769':
        return raw
    with np.load(STEP5 / 'masks' / f'{idx}.npz') as masks:
        return np.ascontiguousarray(raw[masks[condition]])


def setup():
    os.chdir(ROOT / 'tools')
    torch.set_num_threads(4)
    common_utils.set_random_seed(1024)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cfg = EasyDict(ROOT_DIR=ROOT, LOCAL_RANK=0)
    cfg_from_yaml_file('cfgs/kitti_models/second.yaml', cfg)
    logger = logging.getLogger('second_3seed_eval')
    if not logger.handlers:
        logger.addHandler(logging.NullHandler())
    ds = KittiDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=False, root_path=DATA, logger=logger)
    assert type(ds) is KittiDataset and not ds.training and ds.point_feature_encoder.num_point_features == 4
    assert all(not x.NAME.startswith('conference_') and x.NAME != 'random_point_dropout' for x in cfg.DATA_CONFIG.DATA_PROCESSOR)
    ds.get_lidar = types.MethodType(input_provider, ds)
    model = build_network(cfg.MODEL, 3, ds).cuda().eval()
    return cfg, ds, model


def load_weights(model, w_path):
    state = torch.load(w_path, map_location='cpu', weights_only=True)
    sd = state['model_state'] if isinstance(state, dict) and 'model_state' in state else state
    model.load_state_dict(sd, strict=True)
    model.eval()


def forward(model, ds, cfg, condition, infos, run_label, completed_runs=0, total_runs=24):
    ds.evaluation_condition = condition
    ds.kitti_infos = infos
    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=2, collate_fn=ds.collate_batch, pin_memory=True)
    ps = []
    start = time.monotonic()
    for batch in loader:
        assert '_preflight_stats' not in batch and batch['points'].shape[1] == 5 and batch['voxels'].shape[-1] == 4
        load_data_to_gpu(batch)
        with torch.inference_mode():
            result, _ = model(batch)
        ps.extend(ds.generate_prediction_dicts(batch, result, cfg.CLASS_NAMES))
        if not run_label.startswith('smoke') and (len(ps) % 400 == 0 or len(ps) == len(infos)):
            print(f'INFER3D {run_label} {condition} {len(ps)}/{len(infos)} ({time.monotonic() - start:.1f}s)', flush=True)
            atomic_json(
                OUT / 'progress.json',
                dict(
                    stage='infer_3d',
                    run_label=run_label,
                    condition=condition,
                    completed_runs=completed_runs,
                    total_runs=total_runs,
                    frames=len(ps),
                    total=len(infos),
                    elapsed_s=time.monotonic() - start,
                    pid=os.getpid(),
                    updated_unix=time.time(),
                ),
            )
    assert [p['frame_id'] for p in ps] == [i['point_cloud']['lidar_idx'] for i in infos]
    assert all(np.isfinite(p[k]).all() for p in ps for k in ['score', 'boxes_lidar', 'bbox', 'dimensions', 'location'])
    return ps, time.monotonic() - start


def smoke():
    freeze()
    cfg, ds, model = setup()
    w666 = weight_path(666, 'S2_A2_nofilter')
    load_weights(model, w666)
    infos4 = ds.kitti_infos[:4]
    p_clean, s1 = forward(model, ds, cfg, 'full_clean3769', infos4, 'smoke_second_clean')
    p_16, s2 = forward(model, ds, cfg, 'lidar16', infos4, 'smoke_second_lidar16')
    assert len(p_clean) == 4 and len(p_16) == 4
    atomic_json(OUT / 'audit/infer_smoke.json', dict(passed=True, frames=4, clean_s=s1, lidar16_s=s2))
    print('INFER SMOKE PASSED', f'{s1:.2f}s', f'{s2:.2f}s', flush=True)


def run():
    freeze()
    for seed, arm in RUN_ORDER:
        assert json.loads((OUT / f'training/seed{seed}_{arm}/complete.json').read_text(encoding='utf-8'))['complete']
    src = sources(['common.py', 'infer_3d.py'])
    total_runs = len(RUN_ORDER) * len(CONDITIONS)
    marker = OUT / 'inference_3d_complete.json'
    if marker.exists():
        rec = json.loads(marker.read_text(encoding='utf-8'))
        if rec.get('complete') and rec.get('sources') == src and rec.get('runs') == total_runs:
            print('ALL 24 INFERENCE RUNS ALREADY COMPLETE', flush=True)
            return

    cfg, ds, model = setup()
    all_infos = list(ds.kitti_infos)
    assert len(all_infos) == 3769
    completed = 0
    records = []
    for seed, arm in RUN_ORDER:
        run_label = f'seed{seed}_{arm}'
        w = weight_path(seed, arm)
        w_sha = sha(w)
        loaded = False
        for cond in CONDITIONS:
            dest = prediction_path(seed, arm, cond)
            meta = dest.with_suffix('.json')
            if meta.exists() and dest.exists():
                rec = json.loads(meta.read_text(encoding='utf-8'))
                if rec.get('weights_sha256') == w_sha and rec.get('sources') == src and rec.get('prediction_sha256') == sha(dest):
                    completed += 1
                    records.append(rec)
                    continue
            if not loaded:
                load_weights(model, w)
                loaded = True
            ps, secs = forward(model, ds, cfg, cond, all_infos, run_label, completed_runs=completed, total_runs=total_runs)
            dump(dest, ps)
            rec = dict(
                seed=seed,
                arm=arm,
                condition=cond,
                frames=len(ps),
                weights_sha256=w_sha,
                prediction_sha256=sha(dest),
                sources=src,
                seconds=secs,
                stock_KittiDataset=True,
            )
            atomic_json(meta, rec)
            completed += 1
            records.append(rec)
    del model, ds
    torch.cuda.empty_cache()

    # Also verify read-only seed 666 prediction paths exist cleanly
    ids = val_ids()
    for arm in ARMS:
        for cond in CONDITIONS:
            p666 = prediction_path(666, arm, cond)
            assert p666.exists(), p666

    atomic_json(marker, dict(complete=True, runs=total_runs, total_frame_inferences=total_runs * 3769, sources=src, records=records))
    print('ALL 24 NEW SECOND 3D INFERENCE RUNS COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    smoke() if args.smoke else run()