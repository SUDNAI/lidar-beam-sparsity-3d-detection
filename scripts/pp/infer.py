"""Stock KittiDataset evaluation for PointPillars A2_nofilter seeds 667 and 668."""
from common import *
import argparse, types, logging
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
    if condition.startswith('uniform25_'):
        rng = np.random.default_rng(np.random.SeedSequence([int(condition.split('_')[-1]), int(idx)]))
        raw = raw[rng.random(len(raw)) < 0.25]
    elif condition in ['lidar32', 'lidar16', 'range_decay']:
        with np.load(PHYS / 'masks' / (idx + '.npz')) as masks:
            raw = raw[masks[condition]]
    return raw


def setup():
    os.chdir(ROOT / 'tools')
    torch.set_num_threads(4)
    common_utils.set_random_seed(1024)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cfg = EasyDict(ROOT_DIR=ROOT, LOCAL_RANK=0)
    cfg_from_yaml_file('cfgs/kitti_models/pointpillar.yaml', cfg)
    logger = logging.getLogger('pp_3seed_formal_eval')
    if not logger.handlers:
        logger.addHandler(logging.NullHandler())
    ds = KittiDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=False, root_path=DATA, logger=logger)
    assert type(ds) is KittiDataset and not ds.training and ds.point_feature_encoder.num_point_features == 4
    assert all(not x.NAME.startswith('conference_') and x.NAME != 'random_point_dropout' for x in cfg.DATA_CONFIG.DATA_PROCESSOR)
    ds.get_lidar = types.MethodType(input_provider, ds)
    model = build_network(cfg.MODEL, 3, ds).cuda().eval()
    return cfg, ds, model


def forward(model, ds, cfg, condition, infos, model_name):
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
        if len(ps) % 100 == 0 or len(ps) == len(infos):
            print('INFER', model_name, condition, len(ps), '/', len(infos), flush=True)
            if not model_name.startswith('smoke'):
                atomic_json(
                    OUT / 'progress.json',
                    dict(
                        stage='inference',
                        model=model_name,
                        condition=condition,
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
    assert initial_hash(model) != ''
    infos = ds.kitti_infos[:4]
    ps, secs = forward(model, ds, cfg, 'full_clean3769', infos, 'smoke_pp_3seed')
    assert len(ps) == 4
    print('INFERENCE SMOKE PASSED', len(ps), f'{secs:.2f}s', flush=True)


def run():
    freeze()
    assert (OUT / 'training/seed668_A2_nofilter/complete.json').exists()
    cfg, ds, model = setup()
    allinfos = ds.kitti_infos
    byid = {i['point_cloud']['lidar_idx']: i for i in allinfos}
    small = [byid[f] for f in ids500()]
    src = sources(['common.py', 'infer.py'])
    for seed in NEW_SEEDS:
        arm_label = f'seed{seed}_A2_nofilter'
        weights = weight_path(seed, 'A2_nofilter')
        h = sha(weights)
        state = torch.load(weights, map_location='cpu', weights_only=True)
        assert state['epoch'] == 80 and state['it'] == 74240
        model.load_state_dict(state['model_state'], strict=True)
        model.eval()
        for condition in CONDITIONS:
            dest = prediction_path(seed, 'A2_nofilter', condition)
            meta = dest.with_suffix('.json')
            if meta.exists():
                record = json.loads(meta.read_text())
                assert record['weights_sha256'] == h and record['sources'] == src and record['prediction_sha256'] == sha(dest)
                continue
            if dest.exists():
                backup = dest.with_name(dest.stem + f'.uncommitted_{time.time_ns()}.pkl')
                dest.rename(backup)
            ps, seconds = forward(model, ds, cfg, condition, allinfos if condition == 'full_clean3769' else small, arm_label)
            dump(dest, ps)
            atomic_json(
                meta,
                dict(
                    arm=arm_label,
                    seed=seed,
                    condition=condition,
                    frames=len(ps),
                    weights_sha256=h,
                    prediction_sha256=sha(dest),
                    sources=src,
                    seconds=seconds,
                    stock_KittiDataset=True,
                    validation_GT_filtered=False,
                    ring_features=False,
                    ignore_wrapper=False,
                    support_mask=False,
                ),
            )
        assert sha(weights) == h
    atomic_json(OUT / 'inference_complete.json', dict(complete=True, seeds=NEW_SEEDS, conditions=CONDITIONS, frames=14538, epoch=80))
    print('ALL PP 3-SEED INFERENCE COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    smoke() if args.smoke else run()