"""Mirror status, reports, CSVs, figures, and scripts to Windows output directory."""
from common import *
import shutil


def mirror_status():
    dest = Path(os.environ.get('WIN_OUT', '')) if os.environ.get('WIN_OUT') else None
    if dest is None:
        return None
    dest.mkdir(parents=True, exist_ok=True)
    for name in [
        'REPORT.md',
        'STATUS_REVIEW.md',
        'protocol.json',
        'progress.json',
        'pipeline_status.json',
        'gate_decisions.json',
        'complete.json',
        'final_integrity_checks.json',
    ]:
        if (OUT / name).exists():
            shutil.copy2(OUT / name, dest / name)
    for seed in NEW_SEEDS:
        for name in ['epochs.csv', 'initialization.json', 'complete.json']:
            p = OUT / 'training' / f'seed{seed}_A2_nofilter' / name
            if p.exists():
                q = dest / 'training' / f'seed{seed}_A2_nofilter' / name
                q.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, q)
    (dest / 'EXPORT_README.md').write_text(
        '# PointPillars A2_nofilter 三种子复验审核副本\n\n'
        '入口 `REPORT.md` 与 `STATUS_REVIEW.md`。\n\n'
        '此副本包含报告、协议、CSV、图表与复现代码；断点、大型预测/IoU 缓存与纯权重保留在训练输出目录。\n',
        encoding='utf-8',
    )
    return dest


if __name__ == '__main__':
    dest = mirror_status()
    if dest is None:
        print('WIN_OUT not set; mirror step skipped.', flush=True)
        return
    copied = []
    for p in sorted(OUT.rglob('*')):
        if not p.is_file() or p.suffix.lower() not in ['.md', '.csv', '.png', '.py', '.json', '.txt', '.yaml']:
            continue
        rel = p.relative_to(OUT)
        if 'checkpoints' in rel.parts or 'attempts' in rel.parts or rel.name == 'export_checks.json':
            continue
        q = dest / rel
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, q)
        assert sha(p) == sha(q), rel
        copied.append(str(rel))
    atomic_json(
        OUT / 'export_checks.json',
        dict(
            passed=True,
            destination=str(dest),
            files=len(copied),
            weights_and_large_caches='retained canonical WSL only',
        ),
    )
    shutil.copy2(OUT / 'export_checks.json', dest / 'export_checks.json')
    print('REVIEW EXPORTED', len(copied), flush=True)