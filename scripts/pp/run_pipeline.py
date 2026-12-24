"""Coordinator for serial PointPillars A2_nofilter seeds 667 and 668 + 3-seed evaluation."""
from common import *
import fcntl, subprocess, traceback
from export_review import mirror_status


def alive(pid, script):
    try:
        return str(OUT / 'scripts' / script).encode() in Path(f'/proc/{int(pid)}/cmdline').read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        return False


def update(stage, pid=None, **extra):
    atomic_json(
        OUT / 'pipeline_status.json',
        dict(
            status='running',
            stage=stage,
            pid=pid,
            coordinator_pid=os.getpid(),
            updated_unix=time.time(),
            scope='PointPillars A2_nofilter seeds 667 then 668 + 3-seed eval',
            **extra,
        ),
    )
    try:
        mirror_status()
    except OSError as exc:
        print('WINDOWS STATUS MIRROR', str(exc), flush=True)


def run_stage(stage, script, args, marker):
    if marker.exists():
        return
    spec = json.loads((OUT / 'audit/launch_checks.json').read_text())
    assert_sources(spec['training_sources'])
    active_path = OUT / 'active_job.json'
    if active_path.exists():
        old = json.loads(active_path.read_text())
        if old['stage'] == stage and alive(old['pid'], script):
            update(stage, old['pid'], adopted_existing_child=True)
            while alive(old['pid'], script):
                time.sleep(20)
                update(stage, old['pid'], adopted_existing_child=True)
            if marker.exists():
                return
    for attempt in range(1, 4):
        with (OUT / 'logs' / (stage + '.log')).open('a', encoding='utf-8') as log:
            child = subprocess.Popen(
                [sys.executable, '-B', str(OUT / 'scripts' / script), *args],
                cwd=ROOT,
                env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1'},
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            atomic_json(
                active_path,
                dict(
                    stage=stage,
                    pid=child.pid,
                    script=script,
                    args=args,
                    attempt=attempt,
                    started_unix=time.time(),
                ),
            )
            update(stage, child.pid, attempt=attempt)
            last_epoch = -1
            while child.poll() is None:
                time.sleep(20)
                update(stage, child.pid, attempt=attempt)
                if stage.startswith('train_') and (OUT / 'progress.json').exists():
                    p = json.loads((OUT / 'progress.json').read_text())
                    e = p.get('epoch', 0)
                    if e != last_epoch:
                        subprocess.run(
                            [sys.executable, '-B', str(OUT / 'scripts/report.py')],
                            cwd=ROOT,
                            env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
                            check=True,
                        )
                        last_epoch = e
            if child.returncode == 0 and marker.exists():
                return
        print('STAGE FAILED', stage, child.returncode, 'attempt', attempt, flush=True)
        if attempt < 3:
            time.sleep(30)
    raise RuntimeError(f'{stage} failed after 3 attempts; see logs/{stage}.log')


def main():
    freeze()
    lock = (OUT / 'pipeline.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print('Existing coordinator owns this experiment; no second GPU job started', flush=True)
        return
    spec = json.loads((OUT / 'audit/launch_checks.json').read_text())
    assert spec['passed']
    assert_sources(spec['training_sources'])
    atomic_json(OUT / 'coordinator.json', dict(pid=os.getpid(), started_unix=time.time()))
    try:
        run_stage('train_seed667', 'train_arm.py', ['--seed', '667'], OUT / 'training/seed667_A2_nofilter/complete.json')
        run_stage('train_seed668', 'train_arm.py', ['--seed', '668'], OUT / 'training/seed668_A2_nofilter/complete.json')
        run_stage('inference', 'infer.py', [], OUT / 'inference_complete.json')
        run_stage('evaluation', 'evaluate.py', [], OUT / 'evaluation_complete.json')
        run_stage('report', 'report.py', [], OUT / 'report_complete.json')
        run_stage('verification', 'verify.py', [], OUT / 'complete.json')
        subprocess.run(
            [sys.executable, '-B', str(OUT / 'scripts/export_review.py')],
            cwd=ROOT,
            check=True,
            env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
        )
        atomic_json(
            OUT / 'pipeline_status.json',
            dict(
                status='complete_awaiting_user_review',
                step5_started=False,
                additional_second_seeds_started=False,
                finished_unix=time.time(),
            ),
        )
        mirror_status()
        print('ALL AUTHORIZED WORK COMPLETE; STOPPED', flush=True)
    except Exception:
        atomic_json(
            OUT / 'pipeline_status.json',
            dict(
                status='failed_requires_attention',
                traceback=traceback.format_exc(),
                updated_unix=time.time(),
                step5_started=False,
                additional_second_seeds_started=False,
            ),
        )
        mirror_status()
        raise


if __name__ == '__main__':
    main()