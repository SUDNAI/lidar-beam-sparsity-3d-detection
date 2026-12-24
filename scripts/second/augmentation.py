"""Isolated training-only adapter for SECONDNet S0_plain, S1_uniform_dropout, and S2_A2_nofilter.
Zero edits to tracked pcdet files, old configs, or old datasets.
"""
from common import *
from functools import partial
import torch
from easydict import EasyDict
from pcdet.config import cfg_from_yaml_file
from pcdet.datasets import build_dataloader
import pcdet.datasets as datasets
from pcdet.datasets.kitti.kitti_dataset import KittiDataset
from pcdet.datasets.processor.data_processor import DataProcessor
from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils as roi
from pcdet.utils import box_utils, common_utils


def point_counts(points, boxes):
    if not len(boxes):
        return np.zeros(0, dtype=np.int64)
    return roi.points_in_boxes_cpu(
        torch.from_numpy(np.ascontiguousarray(points[:, :3], dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(boxes[:, :7], dtype=np.float32)),
    ).numpy().sum(1)


def conference_range(self, data_dict=None, config=None):
    if data_dict is None:
        return partial(conference_range, self, config=config)
    if self.training and config.REMOVE_OUTSIDE_BOXES and '_gt_origin' in data_dict:
        keep = box_utils.mask_boxes_outside_range_numpy(
            data_dict['gt_boxes'],
            self.point_cloud_range,
            min_num_corners=config.get('min_num_corners', 1),
            use_center_to_filter=config.get('USE_CENTER_TO_FILTER', True),
        )
        data_dict['_gt_origin'] = data_dict['_gt_origin'][keep]
    return DataProcessor.mask_points_and_boxes_outside_range(self, data_dict, config)


def conference_sparsity(self, data_dict=None, config=None):
    if data_dict is None:
        return partial(conference_sparsity, self, config=config)
    points = data_dict['points']
    t = time.perf_counter()
    before = len(points)
    boxes = data_dict['gt_boxes']
    origin = data_dict.get('_gt_origin', np.zeros(len(boxes), dtype=np.int8))
    mode = 'none'
    trigger = False
    stride = 0
    phase = -1
    if not self.training:
        data_dict['points'] = np.ascontiguousarray(points[:, :4])
        return data_dict
    if not hasattr(self, '_point_dropout_rng'):
        self._point_dropout_rng = np.random.default_rng(
            np.random.SeedSequence([20261211, torch.initial_seed()])
        )
        if config.ARM == 'S2_A2_nofilter':
            self._physical_mode_rng = np.random.default_rng(
                np.random.SeedSequence([20261213, torch.initial_seed(), 2])
            )
    counts0 = point_counts(points, boxes)
    trigger = self._point_dropout_rng.random() < 0.5
    if trigger:
        keep_rate = self._point_dropout_rng.uniform(0.25, 1.0)
        uniform_mask = self._point_dropout_rng.random(len(points)) < keep_rate
        if config.ARM == 'S2_A2_nofilter' and self._physical_mode_rng.random() >= 0.5:
            stride = int(self._physical_mode_rng.choice([2, 4]))
            phase = int(self._physical_mode_rng.integers(stride))
            mode = 'line' + str(64 // stride)
            assert points.shape[1] == 5 and np.all(points[:, 4] == points[:, 4].astype(int))
            mask = points[:, 4].astype(np.int16) % stride == phase
        else:
            mode = 'uniform'
            mask = uniform_mask
        points = points[mask]
    counts = point_counts(points, boxes) if trigger else counts0
    low_support = (counts < 5) & trigger
    remove = np.zeros(len(boxes), dtype=bool)
    row = dict(
        frame_id=str(data_dict.get('frame_id', 'unit')),
        branch=mode,
        triggered=bool(trigger),
        stride=stride,
        phase=phase,
        input_points=int(before),
        kept_points=int(len(points)),
        removed_gt=0,
        remaining_gt=int(len(boxes)),
        low_support_gt=int(low_support.sum()),
    )
    for c, cls in enumerate(CLASSES, 1):
        use = boxes[:, -1].astype(int) == c
        for field, flag in [
            ('total', np.ones(len(boxes), bool)),
            ('pre_lt5', counts0 < 5),
            ('post_lt5', counts < 5),
            ('removed', remove),
            ('induced', (counts0 >= 5) & low_support),
            ('total_original', origin == 0),
            ('total_db', origin == 1),
            ('low_support', low_support),
            ('low_support_empty', (counts == 0) & low_support),
            ('low_support_1to4', (counts > 0) & low_support),
            ('low_support_original', low_support & (origin == 0)),
            ('low_support_db', low_support & (origin == 1)),
        ]:
            row[cls + '_' + field] = int(np.sum(use & flag))
    row['sparsity_filter_ms'] = (time.perf_counter() - t) * 1000.0
    row['points_sha256'] = hashlib.sha256(np.ascontiguousarray(points[:, :4]).tobytes()).hexdigest()
    row['gt_sha256'] = hashlib.sha256(np.ascontiguousarray(boxes).tobytes()).hexdigest()
    data_dict['points'] = np.ascontiguousarray(points[:, :4])
    data_dict['gt_boxes'] = boxes
    data_dict['_gt_origin'] = origin
    data_dict['_preflight_stats'] = row
    return data_dict


DataProcessor.conference_range = conference_range
DataProcessor.conference_sparsity = conference_sparsity


class RingEncoder:
    def __init__(self, base):
        self.base = base

    @property
    def num_point_features(self):
        return self.base.num_point_features

    def forward(self, data_dict):
        points = data_dict['points']
        rings = points[:, 4:5].copy()
        data_dict['points'] = points[:, :4]
        data_dict = self.base.forward(data_dict)
        data_dict['points'] = np.c_[data_dict['points'], rings].astype(np.float32)
        return data_dict


class OriginSampler:
    def __init__(self, base):
        self.base = base

    def __call__(self, data_dict):
        before = data_dict['gt_boxes']
        valid_count = int(np.sum(data_dict['gt_boxes_mask']))
        result = self.base(data_dict=data_dict)
        if result['gt_boxes'] is before:
            result['_gt_origin'] = np.zeros(len(before), dtype=np.int8)
        else:
            result['_gt_origin'] = np.r_[
                np.zeros(valid_count, dtype=np.int8),
                np.ones(len(result['gt_boxes']) - valid_count, dtype=np.int8),
            ]
        return result


class ConferenceKitti(KittiDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.preflight_arm = self.dataset_cfg.PREFLIGHT_ARM
        self._raw_ring_ms = 0.0
        self._raw_load_ms = 0.0
        if self.training:
            sampler = self.data_augmentor.data_augmentor_queue[0]
            assert sampler.__class__.__name__ == 'DataBaseSampler'
            if self.preflight_arm in ('S1_uniform_dropout', 'S2_A2_nofilter'):
                self.data_augmentor.data_augmentor_queue[0] = OriginSampler(sampler)
            if self.preflight_arm == 'S2_A2_nofilter':
                self.point_feature_encoder = RingEncoder(self.point_feature_encoder)

    def get_lidar(self, idx):
        start = time.perf_counter()
        points = super().get_lidar(idx)
        self._raw_load_ms = (time.perf_counter() - start) * 1000.0
        if self.preflight_arm != 'S2_A2_nofilter':
            self._raw_ring_ms = 0.0
            return points
        start = time.perf_counter()
        rings = np.load(CACHE / 'rings' / f'{idx}.npy')
        assert len(rings) == len(points)
        self._raw_ring_ms = (time.perf_counter() - start) * 1000.0
        return np.c_[points, rings.astype(np.float32)].astype(np.float32)

    def prepare_data(self, data_dict):
        if self.training:
            gt_boxes_mask = np.array([n in self.class_names for n in data_dict['gt_names']], dtype=np.bool_)
            calib = data_dict.get('calib')
            data_dict = self.data_augmentor.forward(
                data_dict={**data_dict, 'gt_boxes_mask': gt_boxes_mask}
            )
            if calib is not None:
                data_dict['calib'] = calib
            if self.preflight_arm in ('S1_uniform_dropout', 'S2_A2_nofilter'):
                assert len(data_dict['_gt_origin']) == len(data_dict['gt_boxes'])
        data_dict = self.set_lidar_aug_matrix(data_dict)
        selected = common_utils.keep_arrays_by_name(data_dict['gt_names'], self.class_names)
        data_dict['gt_boxes'] = data_dict['gt_boxes'][selected]
        data_dict['gt_names'] = data_dict['gt_names'][selected]
        if '_gt_origin' in data_dict:
            data_dict['_gt_origin'] = data_dict['_gt_origin'][selected]
        gt_classes = np.array([self.class_names.index(n) + 1 for n in data_dict['gt_names']], dtype=np.int32)
        data_dict['gt_boxes'] = np.concatenate(
            (data_dict['gt_boxes'], gt_classes.reshape(-1, 1).astype(np.float32)), axis=1
        )
        if data_dict.get('gt_boxes2d') is not None:
            data_dict['gt_boxes2d'] = data_dict['gt_boxes2d'][selected]
        data_dict = self.point_feature_encoder.forward(data_dict)
        data_dict = self.data_processor.forward(data_dict=data_dict)
        if '_preflight_stats' in data_dict:
            row = data_dict['_preflight_stats']
        else:
            pts = data_dict['points']
            boxes = data_dict['gt_boxes']
            row = dict(
                frame_id=str(data_dict.get('frame_id', 'unit')),
                branch='plain',
                triggered=False,
                stride=0,
                phase=-1,
                input_points=int(len(pts)),
                kept_points=int(len(pts)),
                removed_gt=0,
                remaining_gt=int(len(boxes)),
                low_support_gt=0,
                sparsity_filter_ms=0.0,
                points_sha256=hashlib.sha256(np.ascontiguousarray(pts[:, :4]).tobytes()).hexdigest(),
                gt_sha256=hashlib.sha256(np.ascontiguousarray(boxes).tobytes()).hexdigest(),
            )
            for c, cls in enumerate(CLASSES, 1):
                cnt = int(np.sum(boxes[:, -1].astype(int) == c)) if len(boxes) else 0
                row[cls + '_total'] = cnt
                for field in [
                    'pre_lt5', 'post_lt5', 'removed', 'induced',
                    'total_original', 'total_db', 'low_support',
                    'low_support_empty', 'low_support_1to4',
                    'low_support_original', 'low_support_db',
                ]:
                    row[cls + '_' + field] = 0
        row['raw_ring_ms'] = self._raw_ring_ms
        row['raw_load_ms'] = self._raw_load_ms
        data_dict['_preflight_stats'] = row
        data_dict.pop('gt_names', None)
        data_dict.pop('_gt_origin', None)
        assert data_dict['points'].shape[1] == 4 and data_dict['voxels'].shape[-1] == 4
        return data_dict

    @staticmethod
    def collate_batch(batch_list, _unused=False):
        samples = [dict(d) for d in batch_list]
        stats = [d.pop('_preflight_stats', {}) for d in samples]
        ret = KittiDataset.collate_batch(samples)
        ret['_preflight_stats'] = stats
        return ret


datasets.__all__['ConferenceKitti'] = ConferenceKitti


def config_for(arm):
    assert arm in ARMS, arm
    os.chdir(ROOT / 'tools')
    cfg = EasyDict(ROOT_DIR=ROOT, LOCAL_RANK=0)
    cfg_from_yaml_file('cfgs/kitti_models/second.yaml', cfg)
    cfg.DATA_CONFIG.DATASET = 'ConferenceKitti'
    cfg.DATA_CONFIG.PREFLIGHT_ARM = arm
    if arm in ('S1_uniform_dropout', 'S2_A2_nofilter'):
        processors = []
        for c in cfg.DATA_CONFIG.DATA_PROCESSOR:
            c = copy.deepcopy(c)
            if c.NAME == 'mask_points_and_boxes_outside_range':
                c.NAME = 'conference_range'
            if c.NAME == 'transform_points_to_voxels':
                processors.append(EasyDict(NAME='conference_sparsity', ARM=arm))
            processors.append(c)
        cfg.DATA_CONFIG.DATA_PROCESSOR = processors
    if arm == 'S2_A2_nofilter':
        db = next(c for c in cfg.DATA_CONFIG.DATA_AUGMENTOR.AUG_CONFIG_LIST if c.NAME == 'gt_sampling')
        db.DB_INFO_PATH = [str(CACHE / 'dbinfos5.pkl')]
        db.NUM_POINT_FEATURES = 5
    return cfg


def build(arm, seed, batch_size=4, workers=4):
    import logging
    cfg = config_for(arm)
    logger = logging.getLogger(f'second_3seed_{seed}_{arm}')
    if not logger.handlers:
        logger.addHandler(logging.NullHandler())
    dataset, loader, _ = build_dataloader(
        cfg.DATA_CONFIG,
        cfg.CLASS_NAMES,
        batch_size,
        False,
        root_path=DATA,
        workers=workers,
        seed=seed,
        training=True,
        logger=logger,
    )
    return cfg, dataset, loader