"""Detached launcher for SECONDNet 3-seed replication."""
from common import *
import subprocess


def main():
    freeze()
    checks = json.loads((OUT / 'audit/launch_checks.json').read_text(encoding='utf-8'))
    assert checks['passed']
    expected = list(checks['pipeline_sources'].keys())
    assert checks['pipeline_sources'] == sources(expected), 'Scripts modified after prelaunch check!'

    atomic_json(OUT / 'progress.json', dict(stage='queued', prelaunch_checks_passed=True, updated_unix=time.time()))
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
        dict(coordinator_pid=child.pid, detached=True, log=str(OUT / 'logs/coordinator.log'), started_unix=time.time()),
    )
    print('SECOND 3-SEED PIPELINE LAUNCHED PID:', child.pid, flush=True)


if __name__ == '__main__':
    main()