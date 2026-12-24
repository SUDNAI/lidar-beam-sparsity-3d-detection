"""Detached launcher for PointPillars A2_nofilter seeds 667 and 668 pipeline."""
from common import *
import subprocess

if __name__ == '__main__':
    freeze()
    checks = json.loads((OUT / 'audit/launch_checks.json').read_text())
    assert checks['passed']
    training = sources(['common.py', 'augmentation.py', 'train_arm.py'])
    assert checks['training_sources'] == training
    if not (OUT / 'training/seed667_A2_nofilter/initialization.json').exists():
        atomic_json(
            OUT / 'progress.json',
            dict(
                stage='queued',
                first_arm='seed667_A2_nofilter',
                next_arm='seed668_A2_nofilter',
                prelaunch_checks_passed=True,
                updated_unix=time.time(),
            ),
        )
    subprocess.run(
        [sys.executable, '-B', str(OUT / 'scripts/report.py')],
        cwd=ROOT,
        check=True,
        env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
    )
    with (OUT / 'logs/coordinator.log').open('a', encoding='utf-8') as log:
        child = subprocess.Popen(
            [sys.executable, '-B', str(OUT / 'scripts/run_pipeline.py')],
            cwd=ROOT,
            env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1'},
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    atomic_json(
        OUT / 'launch_process.json',
        dict(
            coordinator_pid=child.pid,
            detached=True,
            log=str(OUT / 'logs/coordinator.log'),
            started_unix=time.time(),
        ),
    )
    print('FORMAL PIPELINE LAUNCHED', child.pid, flush=True)