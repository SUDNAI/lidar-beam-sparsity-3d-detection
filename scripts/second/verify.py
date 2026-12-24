"""Final integrity checks for SECONDNet 3-seed training, inference, evaluation, and paper upgrade."""
from common import *
import subprocess


def verify_streams():
    sig = hashlib.sha256()
    total = 0
    for seed, arm in RUN_ORDER:
        folder = OUT / f'training/seed{seed}_{arm}'
        for e in range(1, 81):
            ck = json.loads((folder / 'checkpoints' / f'epoch_{e:03d}.json').read_text(encoding='utf-8'))
            p = Path(ck['extra']['attempt_dir']) / 'samples.csv'
            rows = read_csv(p)
            assert len(rows) == 3712 and len({r['frame_id'] for r in rows}) == 3712, (seed, arm, e)
            assert all(r['removed_gt'] == '0' for r in rows), (seed, arm, e)
            for r in rows:
                sig.update((f'{seed}_{arm}_{e}_' + r['frame_id'] + r['points_sha256'] + r['branch']).encode('utf-8'))
            total += len(rows)
    assert total == 6 * 80 * 3712
    atomic_json(OUT / 'audit/full_sampling_checks.json', dict(passed=True, total_exposures=total, signature_sha256=sig.hexdigest()))
    return total


def main():
    freeze()
    assert json.loads((OUT / 'report_complete.json').read_text(encoding='utf-8'))['complete']
    git_diff_now = hashlib.sha256(subprocess.check_output(['git', '-C', str(ROOT), 'diff'])).hexdigest()
    assert git_diff_now == BASELINE_GIT_DIFF_SHA256, f'Tracked repo files changed! {git_diff_now}'

    exposures = verify_streams()
    for seed, arm in RUN_ORDER:
        folder = OUT / f'training/seed{seed}_{arm}'
        meta = json.loads((folder / 'complete.json').read_text(encoding='utf-8'))
        assert meta['epoch'] == 80 and meta['updates'] == 74240
        assert meta['initial_state_sha256'] == EXPECTED_INIT[str(seed)]
        assert sha(folder / 'weights_epoch80.pth') == meta['weights_sha256']
        ep_rows = read_csv(folder / 'epochs.csv')
        assert len(ep_rows) == 80 and [int(x['epoch']) for x in ep_rows] == list(range(1, 81))
        for e in range(81):
            ck = json.loads((folder / 'checkpoints' / f'epoch_{e:03d}.json').read_text(encoding='utf-8'))
            assert ck['epoch'] == e and ck['updates'] == e * 928 and sha(ck['file']) == ck['sha256']

    inf = json.loads((OUT / 'inference_3d_complete.json').read_text(encoding='utf-8'))
    assert inf['complete'] and inf['runs'] == 24 and inf['total_frame_inferences'] == 24 * 3769
    for rec in inf['records']:
        assert sha(prediction_path(rec['seed'], rec['arm'], rec['condition'])) == rec['prediction_sha256']

    off = json.loads((OUT / 'audit/official_ap_checks.json').read_text(encoding='utf-8'))
    assert off['passed'] and off['count'] >= 12 and max(x['max_abs_diff'] for x in off['checks']) < 1e-9

    rep = read_csv(OUT / 'audit/seed666_replay_checks.csv')
    assert len(rep) == 144 and max(float(r['abs_diff']) for r in rep) < 1e-6

    assert len(read_csv(OUT / 'evaluation/second_per_seed_metrics_3769.csv')) == 432
    assert len(read_csv(OUT / 'summary_second_3seed_3769.csv')) == 144

    for fig in ['fig1_full3769_ood_ap.png', 'fig2_fusion_ablation_recall_fp.png', 'fig3_latency_pareto.png', 'fig4_clean_cyclist_recovery.png']:
        assert (OUT / 'plots' / fig).exists()
        if PAPER_SCRATCH.exists():
            assert sha(OUT / 'plots' / fig) == sha(PAPER_SCRATCH / 'figures' / fig)

    res = dict(
        passed=True, git_diff_unchanged=True, baseline_git_diff_sha256=git_diff_now,
        total_training_exposures=exposures, inference_runs=24, official_ap_checks=off['count'],
        seed666_replay_max_diff=max(float(r['abs_diff']) for r in rep),
        verified_unix=time.time(),
    )
    atomic_json(OUT / 'final_integrity_checks.json', res)
    atomic_json(OUT / 'complete.json', dict(complete=True, passed=True, finished_unix=time.time()))
    print('ALL SECOND 3-SEED FINAL INTEGRITY CHECKS PASSED', flush=True)


if __name__ == '__main__':
    main()