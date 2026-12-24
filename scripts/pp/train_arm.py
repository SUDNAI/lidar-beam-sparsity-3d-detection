"""Serial trainer for PointPillars A2_nofilter seeds 667 and 668 (80 epochs each)."""
from augmentation import *
import argparse, fcntl, random, uuid, traceback
from pcdet.models import build_network, model_fn_decorator
from train_utils.optimization import build_optimizer, build_scheduler

TRAIN_SOURCES = ['common.py', 'augmentation.py', 'train_arm.py']
WRAPPER_KEYS = ['_lr', '_mom', '_beta', '_wd', 'true_wd', 'bn_wd']


def cpu_copy(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: cpu_copy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [cpu_copy(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(cpu_copy(x) for x in obj)
    return copy.deepcopy(obj)


def rng_state():
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch_cpu=torch.get_rng_state(),
        torch_cuda=torch.cuda.get_rng_state_all(),
    )


def set_rng(d):
    random.setstate(d['python'])
    np.random.set_state(d['numpy'])
    torch.set_rng_state(d['torch_cpu'])
    torch.cuda.set_rng_state_all(d['torch_cuda'])


def setup(seed):
    assert seed in NEW_SEEDS, seed
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    common_utils.set_random_seed(seed)
    cfg, ds, loader = build('PointPillar', 'A2', 'cached', 4, 4, seed=seed)
    assert len(ds) == 3712 and len(loader) == 928 and ds.point_feature_encoder.num_point_features == 4
    model = build_network(cfg.MODEL, 3, ds)
    h = initial_hash(model)
    assert h == EXPECTED_INIT[seed], (seed, h, EXPECTED_INIT[seed])
    assert sum(p.numel() for p in model.parameters()) == EXPECTED_PARAMS
    model.cuda().train()
    optimizer = build_optimizer(model, cfg.OPTIMIZATION)
    scheduler, _ = build_scheduler(optimizer, 928, 80, -1, cfg.OPTIMIZATION)
    return cfg, ds, loader, model, optimizer, scheduler


def checkpoint_state(model, optimizer, seed, epoch, updates, source_hashes, extra=None):
    return dict(
        seed=seed,
        epoch=epoch,
        updates=updates,
        model_state=cpu_copy(model.state_dict()),
        optimizer_state=cpu_copy(optimizer.state_dict()),
        optimizer_wrapper={k: copy.deepcopy(getattr(optimizer, k)) for k in WRAPPER_KEYS},
        rng=rng_state(),
        initial_state_sha256=EXPECTED_INIT[seed],
        sources=source_hashes,
        protocol_sha256=sha(OUT / 'protocol.json'),
        scheduler=dict(horizon_epochs=80, total_steps=74240, next_step=updates),
        extra=extra or {},
    )


def write_checkpoint(directory, state):
    directory.mkdir(parents=True, exist_ok=True)
    name = f'epoch_{state["epoch"]:03d}_{uuid.uuid4().hex[:12]}.pth'
    target = directory / name
    tmp = target.with_suffix('.tmp')
    assert not target.exists()
    with tmp.open('wb') as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, target)
    record = dict(
        seed=state['seed'],
        epoch=state['epoch'],
        updates=state['updates'],
        file=str(target),
        sha256=sha(target),
        sources=state['sources'],
        protocol_sha256=state['protocol_sha256'],
        extra=state['extra'],
    )
    atomic_json(directory / f'epoch_{state["epoch"]:03d}.json', record)
    return record


def restore(record, model, optimizer, seed, strict_budget=True):
    p = Path(record['file'])
    assert OUT in p.resolve().parents and sha(p) == record['sha256']
    assert_sources(record['sources'])
    assert record['protocol_sha256'] == sha(OUT / 'protocol.json')
    state = torch.load(p, map_location='cpu', weights_only=False)
    assert state['initial_state_sha256'] == EXPECTED_INIT[seed]
    if strict_budget:
        assert state['updates'] == state['epoch'] * 928 and 0 <= state['epoch'] <= 80
    model.load_state_dict(state['model_state'], strict=True)
    optimizer.load_state_dict(state['optimizer_state'])
    for k, v in state['optimizer_wrapper'].items():
        setattr(optimizer, k, v)
    set_rng(state['rng'])
    return state


def epoch_loop(model, optimizer, scheduler, loader, cfg, epoch, updates, dest, progress_arm=None):
    fn = model_fn_decorator()
    rows = []
    sample_rows = []
    signature = hashlib.sha256()
    start = time.perf_counter()
    previous = start
    grad_clip = float(cfg.OPTIMIZATION.GRAD_NORM_CLIP)
    try:
        for step, batch in enumerate(loader):
            ready = time.perf_counter()
            ss = batch.pop('_preflight_stats')
            frames = list(batch['frame_id'])
            sample_rows.extend(ss)
            for r in ss:
                signature.update((r['frame_id'] + r['points_sha256'] + r['gt_sha256'] + r['branch']).encode())
            scheduler.step(updates, epoch)
            optimizer.zero_grad()
            ret = fn(model, batch)
            assert torch.isfinite(ret.loss).all()
            ret.loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            assert torch.isfinite(norm).all()
            optimizer.step()
            torch.cuda.synchronize()
            updates += 1
            done = time.perf_counter()
            rows.append(
                dict(
                    epoch=epoch + 1,
                    update=updates,
                    step=step + 1,
                    loss=float(ret.loss.detach()),
                    grad_norm=float(norm),
                    lr=float(optimizer.lr),
                    momentum=float(optimizer.mom),
                    loader_ms=(ready - previous) * 1000,
                    step_ms=(done - previous) * 1000,
                    frame_ids=' '.join(frames),
                )
            )
            if progress_arm and ((step + 1) % 100 == 0 or step == 0 or step + 1 == len(loader)):
                atomic_json(
                    OUT / 'progress.json',
                    dict(
                        stage='training',
                        arm=progress_arm,
                        epoch=epoch + 1,
                        epochs=80,
                        step=step + 1,
                        steps_per_epoch=len(loader),
                        committed_epochs=epoch,
                        updates_in_memory=updates,
                        target_updates=74240,
                        last_loss=rows[-1]['loss'],
                        elapsed_epoch_s=done - start,
                        pid=os.getpid(),
                        updated_unix=time.time(),
                    ),
                )
            previous = done
        assert len(rows) == len(loader)
        assert len(sample_rows) == 4 * len(loader) and len({r['frame_id'] for r in sample_rows}) == len(sample_rows)
        write_csv(dest / 'steps.csv', rows)
        write_csv(dest / 'samples.csv', sample_rows)
        summary = dict(
            epoch=epoch + 1,
            updates=updates,
            frames=len(sample_rows),
            seconds=time.perf_counter() - start,
            mean_loss=float(np.mean([r['loss'] for r in rows])),
            min_loss=float(min(r['loss'] for r in rows)),
            max_loss=float(max(r['loss'] for r in rows)),
            input_fingerprint_sha256=signature.hexdigest(),
            peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2 ** 20,
            peak_reserved_MiB=torch.cuda.max_memory_reserved() / 2 ** 20,
            empty_GT_frames=sum(int(r['remaining_gt']) == 0 for r in sample_rows),
            attempt_dir=str(dest),
        )
        atomic_json(dest / 'epoch_complete.json', summary)
        return updates, summary
    except Exception:
        if rows:
            write_csv(dest / 'partial_steps.csv', rows)
        atomic_json(
            dest / 'failure.json',
            dict(
                epoch=epoch + 1,
                updates_in_memory=updates,
                committed_epoch=epoch,
                traceback=traceback.format_exc(),
            ),
        )
        raise


def run(seed):
    freeze()
    assert json.loads((OUT / 'audit/launch_checks.json').read_text())['passed']
    arm_label = f'seed{seed}_A2_nofilter'
    folder = OUT / 'training' / arm_label
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / 'trainer.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (folder / 'complete.json').exists():
        complete = json.loads((folder / 'complete.json').read_text())
        assert sha(folder / 'weights_epoch80.pth') == complete['weights_sha256']
        print('ALREADY COMPLETE', arm_label, flush=True)
        return
    if seed == 668:
        assert (OUT / 'training/seed667_A2_nofilter/complete.json').exists(), 'seed667 must finish first'
    hash_sources = sources(TRAIN_SOURCES)
    assert hash_sources == json.loads((OUT / 'audit/launch_checks.json').read_text())['training_sources']
    cfg, ds, loader, model, opt, scheduler = setup(seed)
    torch.cuda.reset_peak_memory_stats()
    init = dict(
        arm=arm_label,
        architecture='PointPillar',
        seed=seed,
        initial_state_sha256=initial_hash(model),
        parameter_count=sum(p.numel() for p in model.parameters()),
        batch_size=4,
        epochs=80,
        updates_per_epoch=928,
        sources=hash_sources,
    )
    if (folder / 'initialization.json').exists():
        assert json.loads((folder / 'initialization.json').read_text()) == init
    else:
        atomic_json(folder / 'initialization.json', init)
    (folder / 'effective_config.json').write_text(
        json.dumps(cfg, default=str, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )
    commits = sorted((folder / 'checkpoints').glob('epoch_*.json')) if (folder / 'checkpoints').exists() else []
    epoch = 0
    updates = 0
    resumed = False
    if commits:
        record = json.loads(commits[-1].read_text())
        state = restore(record, model, opt, seed)
        epoch = state['epoch']
        updates = state['updates']
        resumed = True
        del state
        atomic_json(
            folder / f'resume_{time.time_ns()}.json',
            dict(
                from_epoch=epoch,
                updates=updates,
                checkpoint=record['file'],
                note='Only complete epoch committed; incomplete attempt is discarded and rerun',
            ),
        )
    else:
        write_checkpoint(folder / 'checkpoints', checkpoint_state(model, opt, seed, 0, 0, hash_sources))
    started = time.time()
    print('ARM START', arm_label, 'from_epoch', epoch, 'init', init['initial_state_sha256'], flush=True)
    for e in range(epoch, 80):
        assert_sources(hash_sources)
        assert len(loader) == 928
        attempt = folder / 'attempts' / f'epoch_{e+1:03d}_{uuid.uuid4().hex[:10]}'
        attempt.mkdir(parents=True)
        updates, summary = epoch_loop(model, opt, scheduler, loader, cfg, e, updates, attempt, arm_label)
        assert updates == (e + 1) * 928
        record = write_checkpoint(
            folder / 'checkpoints',
            checkpoint_state(model, opt, seed, e + 1, updates, hash_sources, summary),
        )
        atomic_json(folder / 'latest.json', record)
        summaries = [
            json.loads(p.read_text())['extra']
            for p in sorted((folder / 'checkpoints').glob('epoch_*.json'))
            if json.loads(p.read_text())['epoch'] > 0
        ]
        write_csv(folder / 'epochs.csv', summaries)
        print('EPOCH COMMITTED', arm_label, e + 1, updates, record['sha256'], flush=True)
    assert updates == 74240
    final = folder / 'weights_epoch80.pth'
    temp = final.with_suffix('.tmp')
    if final.exists():
        existing = torch.load(final, map_location='cpu', weights_only=True)
        assert existing['epoch'] == 80 and existing['it'] == 74240
        assert all(torch.equal(v.detach().cpu(), existing['model_state'][k]) for k, v in model.state_dict().items())
    else:
        with temp.open('wb') as f:
            torch.save(
                dict(
                    model_state=cpu_copy(model.state_dict()),
                    epoch=80,
                    it=74240,
                    version=str(getattr(model, 'version', 'OpenPCDet')),
                ),
                f,
            )
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, final)
    atomic_json(
        folder / 'complete.json',
        dict(
            complete=True,
            arm=arm_label,
            architecture='PointPillar',
            seed=seed,
            epoch=80,
            updates=74240,
            initial_state_sha256=EXPECTED_INIT[seed],
            weights_sha256=sha(final),
            final_state_sha256=initial_hash(model),
            sources=hash_sources,
            seconds_this_process=time.time() - started,
            resumed=resumed,
            finished_unix=time.time(),
        ),
    )
    print('ARM COMPLETE', arm_label, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, choices=NEW_SEEDS, required=True)
    args = parser.parse_args()
    run(args.seed)