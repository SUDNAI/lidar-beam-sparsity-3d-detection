"""Pre-launch checks and smoke suite for SECONDNet 3-seed replication."""
from common import *
import shutil
import subprocess
import torch


def check_env_and_assets():
    diff_sha = hashlib.sha256(subprocess.check_output(['git', '-C', str(ROOT), 'diff'])).hexdigest()
    assert diff_sha == BASELINE_GIT_DIFF_SHA256, f'Tracked repo diff changed: {diff_sha}'
    assert torch.cuda.is_available(), 'CUDA unavailable'
    free_gb = shutil.disk_usage(ROOT).free / (1024 ** 3)
    assert free_gb > 60.0, f'Need >60 GB free disk for 6 trainings, got {free_gb:.1f} GB'

    # Verify read-only caches, Step 5 outputs, split, and seed 666 predictions/weights
    assert (CACHE / 'dbinfos5.pkl').exists()
    assert (POST / 'split.json').exists()
    assert json.loads((STEP5 / 'complete.json').read_text(encoding='utf-8'))['passed']
    for var in CAM_VARIANTS:
        assert (STEP5 / 'camera' / f'{var}_3769.pkl').exists()
    for arm in ARMS:
        assert weight_path(666, arm).exists()
        for cond in CONDITIONS:
            assert prediction_path(666, arm, cond).exists()
            assert overlap_path(666, arm, cond).exists()

    return dict(git_diff_sha256=diff_sha, gpu=torch.cuda.get_device_name(0), free_gb=round(free_gb, 2))


def run_smoke(script):
    print(f'--- Running {script} --smoke ---', flush=True)
    subprocess.run(
        [sys.executable, '-B', str(OUT / 'scripts' / script), '--smoke'],
        cwd=ROOT,
        check=True,
        env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1'},
    )


def main():
    freeze()
    env = check_env_and_assets()
    run_smoke('train_arm.py')
    run_smoke('infer_3d.py')

    res = dict(
        passed=True,
        env=env,
        training_sources=sources(['common.py', 'augmentation.py', 'train_arm.py']),
        pipeline_sources=sources([
            'common.py', 'augmentation.py', 'train_arm.py', 'infer_3d.py',
            'evaluate_3seed_full3769.py', 'report_and_update_paper.py', 'verify.py', 'export_review.py', 'run_pipeline.py'
        ]),
        train_smoke=json.loads((OUT / 'audit/train_smoke.json').read_text(encoding='utf-8')),
        infer_smoke=json.loads((OUT / 'audit/infer_smoke.json').read_text(encoding='utf-8')),
        checked_unix=time.time(),
    )
    atomic_json(OUT / 'audit/launch_checks.json', res)
    print('ALL SECOND 3-SEED PRE-LAUNCH CHECKS PASSED', flush=True)


if __name__ == '__main__':
    main()