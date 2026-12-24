"""Resumable serial coordinator for SECONDNet 3-seed replication + full 3,769-frame evaluation."""
from common import *
import subprocess


def run_cmd(args, stage_name):
    print(f'=== STAGE START: {stage_name} ===', flush=True)
    subprocess.run(
        [sys.executable, '-B', *args],
        cwd=ROOT,
        check=True,
        env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1'},
    )
    print(f'=== STAGE DONE: {stage_name} ===', flush=True)


def main():
    freeze()
    assert json.loads((OUT / 'audit/launch_checks.json').read_text(encoding='utf-8'))['passed']
    for seed, arm in RUN_ORDER:
        run_cmd([str(OUT / 'scripts/train_arm.py'), '--seed', str(seed), '--arm', arm], f'train seed{seed}_{arm}')
    for script in ['infer_3d.py', 'evaluate_3seed_full3769.py', 'report_and_update_paper.py', 'verify.py', 'export_review.py']:
        run_cmd([str(OUT / 'scripts' / script)], script)
    atomic_json(OUT / 'progress.json', dict(stage='complete', status='finished', pid=os.getpid(), updated_unix=time.time()))
    print('SECOND 3-SEED FULL PIPELINE COMPLETE', flush=True)


if __name__ == '__main__':
    main()