"""Mirror SECONDNet 3-seed reports, CSVs, audit files, plots, and scripts to Windows output folder."""
from common import *
import shutil


def copy_item(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main():
    assert json.loads((OUT / 'complete.json').read_text(encoding='utf-8'))['passed']
    if WIN_OUT is None:
        print('WIN_OUT not set; mirror step skipped.', flush=True)
        return
    WIN_OUT.mkdir(parents=True, exist_ok=True)
    top_files = [
        'REPORT.md', 'STATUS_REVIEW.md', 'protocol.json', 'final_integrity_checks.json', 'complete.json',
        'inference_3d_complete.json', 'evaluation_complete.json', 'report_complete.json',
        'training_summary.csv', 'summary_second_3seed_3769.csv',
        'paired_deltas_second_3seed_3769.csv', 'camera_pareto_second_3seed_3769.csv',
    ]
    copied = []
    for name in top_files:
        p = OUT / name
        if p.exists():
            copy_item(p, WIN_OUT / name)
            copied.append(name)
    for sub in ['evaluation', 'audit', 'plots', 'scripts']:
        sdir = OUT / sub
        if sdir.exists():
            for f in sorted(sdir.iterdir()):
                if f.is_file() and f.suffix in ('.csv', '.json', '.png', '.svg', '.py', '.md'):
                    copy_item(f, WIN_OUT / sub / f.name)
                    copied.append(f'{sub}/{f.name}')
    for rel in copied:
        assert sha(OUT / rel) == sha(WIN_OUT / rel), f'Mirror SHA mismatch: {rel}'
    atomic_json(WIN_OUT / 'mirror_manifest.json', dict(passed=True, count=len(copied), files=copied, exported_unix=time.time()))
    atomic_json(OUT / 'export_complete.json', dict(passed=True, win_out=str(WIN_OUT), count=len(copied), exported_unix=time.time()))
    print(f'MIRRORED {len(copied)} FILES TO {WIN_OUT}', flush=True)


if __name__ == '__main__':
    main()