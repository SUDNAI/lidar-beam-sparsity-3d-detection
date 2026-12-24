"""Pre-launch verification suite for PointPillars A2_nofilter seeds 667 and 668."""
from common import *
import ast, subprocess, shutil
import torch
from pcdet.models import build_network, model_fn_decorator
from train_utils.optimization import build_optimizer, build_scheduler
from pcdet.utils import common_utils
import augmentation as aug
import train_arm
import infer


def main():
    freeze()
    script_files = sorted(p.name for p in (OUT / 'scripts').glob('*.py'))
    for name in script_files:
        ast.parse((OUT / 'scripts' / name).read_text(encoding='utf-8'), filename=name)
    print('1. AST parse OK:', len(script_files), 'scripts', flush=True)

    git_diff_bytes = subprocess.check_output(['git', '-C', str(ROOT), 'diff'])
    git_diff_sha = hashlib.sha256(git_diff_bytes).hexdigest()
    git_status = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain']).decode().splitlines()
    modified_tracked = [line for line in git_status if not line.startswith('?? ')]
    print('2. Git diff SHA256:', git_diff_sha, 'modified tracked count:', len(modified_tracked), flush=True)

    ref_count = 0
    for seed in SEEDS:
        for arm in ARMS:
            if arm == 'A2_nofilter' and seed in NEW_SEEDS:
                continue
            for cond in CONDITIONS:
                pp = prediction_path(seed, arm, cond)
                oc = overlap_cache_path(seed, arm, cond)
                assert pp.is_file(), ('Missing prediction', pp)
                assert oc.is_file(), ('Missing overlap cache', oc)
                if cond == 'full_clean3769':
                    c = load(oc)
                    assert 'overlaps' in c and 'ids' in c and 'prediction_sha256' in c, (seed, arm, cond, list(c.keys()))
                ref_count += 1
    pp666_weights_sha = sha(weight_path(666, 'A2_nofilter'))
    pp666_summary_sha = sha(PP666 / 'summary_metrics.csv')
    print('3. Verified read-only references:', ref_count, 'prediction+overlap pairs', flush=True)

    seed_checks = []
    saved_batches = None
    for seed in NEW_SEEDS:
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        common_utils.set_random_seed(seed)
        cfg, ds, loader = aug.build('PointPillar', 'A2', 'cached', 4, 4, seed=seed)
        assert len(ds) == 3712 and len(loader) == 928, (len(ds), len(loader))
        assert ds.point_feature_encoder.num_point_features == 4
        model = build_network(cfg.MODEL, 3, ds)
        h = initial_hash(model)
        n_params = sum(p.numel() for p in model.parameters())
        assert h == EXPECTED_INIT[seed], (seed, h, EXPECTED_INIT[seed])
        assert n_params == EXPECTED_PARAMS, (seed, n_params)

        model.cuda().train()
        opt = build_optimizer(model, cfg.OPTIMIZATION)
        sched, _ = build_scheduler(opt, 928, 80, -1, cfg.OPTIMIZATION)
        fn = model_fn_decorator()
        torch.cuda.reset_peak_memory_stats()

        it = iter(loader)
        batches = []
        losses = []
        grads = []
        for step in range(2):
            batch = next(it)
            assert batch['voxels'].shape[-1] == 4
            assert batch['points'].shape[1] == 5
            ss = batch.pop('_preflight_stats')
            assert all(int(r['removed_gt']) == 0 for r in ss)
            if seed == 667:
                batches.append(train_arm.cpu_copy(batch))
            sched.step(step, 0)
            opt.zero_grad()
            ret = fn(model, batch)
            assert torch.isfinite(ret.loss).all()
            ret.loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.OPTIMIZATION.GRAD_NORM_CLIP))
            assert torch.isfinite(gn).all()
            opt.step()
            torch.cuda.synchronize()
            losses.append(float(ret.loss.detach()))
            grads.append(float(gn))
        peak_res = torch.cuda.max_memory_reserved() / 2 ** 20
        peak_alloc = torch.cuda.max_memory_allocated() / 2 ** 20
        assert peak_res < 6000.0, peak_res
        if seed == 667:
            saved_batches = batches
        seed_checks.append(
            dict(
                seed=seed,
                init_sha256=h,
                params=n_params,
                losses=losses,
                grad_norms=grads,
                peak_allocated_MiB=peak_alloc,
                peak_reserved_MiB=peak_res,
            )
        )
        print(f'4. Seed {seed} A2_nofilter 2-step GPU OK: losses={losses}, peak_res={peak_res:.1f} MiB', flush=True)
        del model, opt, sched
        torch.cuda.empty_cache()

    tmp_ckpt_dir = OUT / 'audit/_resume_test_tmp'
    if tmp_ckpt_dir.exists():
        shutil.rmtree(tmp_ckpt_dir)
    tmp_ckpt_dir.mkdir(parents=True)
    try:
        train_sources = sources(train_arm.TRAIN_SOURCES)
        common_utils.set_random_seed(667)
        cfg1, ds1, _ = aug.build('PointPillar', 'A2', 'cached', 4, 0, seed=667)
        m1 = build_network(cfg1.MODEL, 3, ds1).cuda().train()
        o1 = build_optimizer(m1, cfg1.OPTIMIZATION)
        s1, _ = build_scheduler(o1, 928, 80, -1, cfg1.OPTIMIZATION)
        fn1 = model_fn_decorator()

        s1.step(0, 0)
        o1.zero_grad()
        r0 = fn1(m1, train_arm.cpu_copy(saved_batches[0]))
        r0.loss.backward()
        torch.nn.utils.clip_grad_norm_(m1.parameters(), 10.0)
        o1.step()
        torch.cuda.synchronize()

        ckpt_rec = train_arm.write_checkpoint(
            tmp_ckpt_dir,
            train_arm.checkpoint_state(m1, o1, 667, 0, 1, train_sources),
        )

        s1.step(1, 0)
        o1.zero_grad()
        r1 = fn1(m1, train_arm.cpu_copy(saved_batches[1]))
        loss_straight = float(r1.loss.detach())
        r1.loss.backward()
        torch.nn.utils.clip_grad_norm_(m1.parameters(), 10.0)
        o1.step()
        torch.cuda.synchronize()
        sd_straight = train_arm.cpu_copy(m1.state_dict())

        del m1, o1, s1
        torch.cuda.empty_cache()
        m2 = build_network(cfg1.MODEL, 3, ds1).cuda().train()
        o2 = build_optimizer(m2, cfg1.OPTIMIZATION)
        s2, _ = build_scheduler(o2, 928, 80, -1, cfg1.OPTIMIZATION)
        fn2 = model_fn_decorator()
        state = train_arm.restore(ckpt_rec, m2, o2, 667, strict_budget=False)
        assert state['updates'] == 1
        s2.step(1, 0)
        o2.zero_grad()
        r2 = fn2(m2, train_arm.cpu_copy(saved_batches[1]))
        loss_resumed = float(r2.loss.detach())
        r2.loss.backward()
        torch.nn.utils.clip_grad_norm_(m2.parameters(), 10.0)
        o2.step()
        torch.cuda.synchronize()
        sd_resumed = train_arm.cpu_copy(m2.state_dict())

        max_param_diff = max(float((sd_straight[k] - sd_resumed[k]).abs().max()) for k in sd_straight)
        loss_diff = abs(loss_straight - loss_resumed)
        assert max_param_diff == 0.0 and loss_diff == 0.0, (max_param_diff, loss_diff)
        print(f'5. Bit-exact resume OK: max_param_diff={max_param_diff}, loss_diff={loss_diff}', flush=True)
        del m2, o2, s2
        torch.cuda.empty_cache()
    finally:
        shutil.rmtree(tmp_ckpt_dir, ignore_errors=True)

    infer.smoke()
    print('6. Inference smoke OK', flush=True)

    launch_record = dict(
        passed=True,
        seeds=NEW_SEEDS,
        architecture='PointPillar',
        parameter_count=EXPECTED_PARAMS,
        expected_init=EXPECTED_INIT,
        training_sources=sources(train_arm.TRAIN_SOURCES),
        all_sources=sources(script_files),
        baseline_git_diff_sha256=git_diff_sha,
        modified_tracked_files=modified_tracked,
        pp666_weights_sha256=pp666_weights_sha,
        pp666_summary_sha256=pp666_summary_sha,
        seed_checks=seed_checks,
        resume_bit_exact=dict(passed=True, max_param_diff=max_param_diff, loss_diff=loss_diff),
        inference_smoke_passed=True,
        checked_unix=time.time(),
    )
    atomic_json(OUT / 'audit/launch_checks.json', launch_record)
    print('ALL PRELAUNCH CHECKS PASSED', flush=True)


if __name__ == '__main__':
    main()