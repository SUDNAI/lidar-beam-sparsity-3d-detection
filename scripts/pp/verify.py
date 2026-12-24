"""Final integrity verification for PointPillars A2_nofilter 3-seed replication."""
from common import *
import subprocess
import torch


def verify_streams():
    evidence = []
    total = 0
    sig = hashlib.sha256()
    for seed in NEW_SEEDS:
        folder = OUT / 'training' / f'seed{seed}_A2_nofilter'
        for e in range(1, 81):
            rec = json.loads((folder / 'checkpoints' / f'epoch_{e:03d}.json').read_text())
            p = Path(rec['extra']['attempt_dir']) / 'samples.csv'
            with p.open(encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == 3712 and len({r['frame_id'] for r in rows}) == 3712, (seed, e)
            assert all(r['removed_gt'] == '0' for r in rows), (seed, e)
            for r in rows:
                sig.update((str(seed) + str(e) + r['frame_id'] + r['points_sha256'] + r['branch']).encode())
            total += len(rows)
            evidence.append(dict(seed=seed, epoch=e, frames=len(rows), removed_gt_zero=True))
    assert total == 2 * 80 * 3712
    atomic_json(
        OUT / 'audit/full_sampling_checks.json',
        dict(
            passed=True,
            epochs_per_seed=80,
            total_exposures=total,
            stream_signature_sha256=sig.hexdigest(),
            records=evidence,
        ),
    )


def main():
    freeze()
    assert json.loads((OUT / 'report_complete.json').read_text())['complete']
    launch = json.loads((OUT / 'audit/launch_checks.json').read_text())
    git_diff_now = hashlib.sha256(
        subprocess.check_output(['git', '-C', str(ROOT), 'diff'])
    ).hexdigest()
    assert git_diff_now == launch['baseline_git_diff_sha256'], 'Tracked repo files changed!'

    assert sha(weight_path(666, 'A2_nofilter')) == launch['pp666_weights_sha256']
    assert sha(PP666 / 'summary_metrics.csv') == launch['pp666_summary_sha256']

    verify_streams()

    training = []
    for seed in NEW_SEEDS:
        folder = OUT / 'training' / f'seed{seed}_A2_nofilter'
        meta = json.loads((folder / 'complete.json').read_text())
        assert meta['epoch'] == 80 and meta['updates'] == 74240
        assert meta['initial_state_sha256'] == EXPECTED_INIT[seed]
        assert sha(folder / 'weights_epoch80.pth') == meta['weights_sha256']
        assert_sources(meta['sources'])
        summaries = read_csv(folder / 'epochs.csv')
        assert len(summaries) == 80 and [int(r['epoch']) for r in summaries] == list(range(1, 81))
        for e in range(81):
            ck = json.loads((folder / 'checkpoints' / f'epoch_{e:03d}.json').read_text())
            assert ck['epoch'] == e and ck['updates'] == e * 928
            assert sha(ck['file']) == ck['sha256']
            assert ck['protocol_sha256'] == sha(OUT / 'protocol.json')
            if e:
                steps = read_csv(Path(ck['extra']['attempt_dir']) / 'steps.csv')
                assert len(steps) == 928 and [int(x['update']) for x in steps] == list(range((e - 1) * 928 + 1, e * 928 + 1))
                assert all(np.isfinite(float(x['loss'])) and np.isfinite(float(x['grad_norm'])) for x in steps)
        state = torch.load(folder / 'weights_epoch80.pth', map_location='cpu', weights_only=True)
        assert state['epoch'] == 80 and state['it'] == 74240
        training.append(dict(seed=seed, arm='A2_nofilter', epochs=80, updates=74240, weights_sha256=meta['weights_sha256']))

    assert (
        json.loads((OUT / 'training/seed667_A2_nofilter/complete.json').read_text())['finished_unix']
        <= (OUT / 'training/seed668_A2_nofilter/initialization.json').stat().st_mtime
    )

    per_seed = read_csv(OUT / 'per_seed_metrics.csv')
    summary = read_csv(OUT / 'summary_3seed.csv')
    deltas = read_csv(OUT / 'paired_deltas_3seed.csv')
    assert len(per_seed) == 162
    assert len(summary) == 54
    assert len(deltas) == 36
    checks = json.loads((OUT / 'evaluation/official_checks.json').read_text())
    assert len(checks) == 16 and max(x['official_AP_max_abs_diff'] for x in checks) < 1e-9
    replay = json.loads((OUT / 'audit/reference_replay_checks.json').read_text())
    assert replay['passed'] and replay['count'] == 126
    gates = json.loads((OUT / 'gate_decisions.json').read_text())
    assert len(gates['criteria']) == 9 and all(type(g['passed']) is bool for g in gates['criteria'])
    assert gates['arm_pass'] == {'A2_nofilter_3seed': all(g['passed'] for g in gates['criteria'])}

    result = dict(
        passed=True,
        git_diff_unchanged=True,
        baseline_git_diff_sha256=git_diff_now,
        training=training,
        official_ap_checks=len(checks),
        reference_replay_checks=replay['count'],
        per_seed_rows=len(per_seed),
        summary_rows=len(summary),
        delta_rows=len(deltas),
        gates=gates['arm_pass'],
        verified_unix=time.time(),
    )
    atomic_json(OUT / 'final_integrity_checks.json', result)
    atomic_json(OUT / 'complete.json', dict(complete=True, passed=True, finished_unix=time.time()))
    print('ALL FINAL INTEGRITY CHECKS PASSED', flush=True)


if __name__ == '__main__':
    main()