"""Live status & final 3-seed report builder for PointPillars A2_nofilter."""
from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def f(v, digits=2):
    if v == '' or v is None:
        return 'N/A'
    return f'{float(v):.{digits}f}'


def write_running_report():
    progress = json.loads((OUT / 'progress.json').read_text()) if (OUT / 'progress.json').exists() else {}
    status = json.loads((OUT / 'pipeline_status.json').read_text()) if (OUT / 'pipeline_status.json').exists() else {}
    lines = [
        '# PointPillars A2_nofilter 3 种子复验（运行中）',
        '',
        '**尚未完成 `seed=667` 与 `seed=668` 正式训练及 9 模型统一评测；此页不包含任何最终结论。**',
        '',
        '顺序：`seed667_A2_nofilter` → `seed668_A2_nofilter` → 原始 `KittiDataset` 推理 → 3 种子对称评测 → 报告与完整性核对 → 停止。',
        '',
        '当前进度（来自 `progress.json`）：',
        '',
        '```json',
        json.dumps(progress, ensure_ascii=False, indent=2),
        '```',
        '',
        '流水线状态：',
        '',
        '```json',
        json.dumps(status, ensure_ascii=False, indent=2),
        '```',
        '',
        '[冻结协议](protocol.json) · [启动预检](audit/launch_checks.json)',
        '',
    ]
    (OUT / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    (OUT / 'STATUS_REVIEW.md').write_text('\n'.join(lines), encoding='utf-8')


def collect_training_tables():
    train_rows = []
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for seed in SEEDS:
        base_dir = PP666 if seed == 666 else OUT
        folder = base_dir / 'training' / ('A2_nofilter' if seed == 666 else f'seed{seed}_A2_nofilter')
        epochs = read_csv(folder / 'epochs.csv')
        comp = json.loads((folder / 'complete.json').read_text())
        init = json.loads((folder / 'initialization.json').read_text())
        xs = [int(r['epoch']) for r in epochs]
        ys = [float(r['mean_loss']) for r in epochs]
        ax.plot(xs, ys, label=f'seed{seed}_A2_nofilter', linewidth=1.8)
        train_rows.append(dict(
            seed=seed,
            arm='A2_nofilter',
            architecture='PointPillar',
            epochs=80,
            updates=74240,
            train_hours=sum(float(r['seconds']) for r in epochs) / 3600.0,
            first_epoch_loss=ys[0],
            last_epoch_loss=ys[-1],
            peak_allocated_MiB=max(float(r['peak_allocated_MiB']) for r in epochs),
            peak_reserved_MiB=max(float(r['peak_reserved_MiB']) for r in epochs),
            empty_gt_exposures=sum(int(r['empty_GT_frames']) for r in epochs),
            initial_state_sha256=init['initial_state_sha256'],
            weights_sha256=comp['weights_sha256'],
        ))
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Mean Training Loss')
    ax.set_title('PointPillars A2_nofilter (seeds 666/667/668) Epoch Mean Training Loss')
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / 'training_loss.png', dpi=160)
    plt.close(fig)
    write_csv(OUT / 'training_summary.csv', train_rows)
    return train_rows


def main():
    freeze()
    if not (OUT / 'evaluation_complete.json').exists():
        write_running_report()
        return
    train_rows = collect_training_tables()
    summary = read_csv(OUT / 'summary_3seed.csv')
    per_seed = read_csv(OUT / 'per_seed_metrics.csv')
    deltas = read_csv(OUT / 'paired_deltas_3seed.csv')
    gates = json.loads((OUT / 'gate_decisions.json').read_text())

    slookup = {(r['arm'], r['scope'], r['class_name']): r for r in summary}
    plookup = {(int(r['seed']), r['arm'], r['scope'], r['class_name']): r for r in per_seed}
    dlookup = {(r['reference'], r['scope'], r['class_name']): r for r in deltas}

    lines = []
    add = lines.append

    def table(headers, body):
        add('| ' + ' | '.join(headers) + ' |')
        add('| ' + ' | '.join(['---'] * len(headers)) + ' |')
        for row in body:
            add('| ' + ' | '.join(str(x) for x in row) + ' |')
        add('')

    add('# PointPillars 3 种子对称总览：plain vs uniform_dropout vs A2_nofilter')
    add('')
    add('完成 `seed=667` 与 `seed=668` 两组 `A2_nofilter` 80 epoch 从头训练，并与已有 `seed=666` `A2_nofilter` 以及 3 个种子的 `plain`、`uniform_dropout`（共 9 个独立训练模型）进行全口径对称汇总。均值 ± 后为 3 个训练种子的样本标准差（`ddof=1`），并非置信区间。')
    add('')
    add('## 训练、初始化与预算（A2_nofilter 三种子）')
    add('')
    table(
        ['种子', 'epoch/有效更新', '训练循环h', '首轮→末轮loss', '峰值allocated/reserved MiB', '初始SHA256', '最终权重SHA256'],
        [
            [
                r['seed'],
                f"{r['epochs']} / {r['updates']}",
                f(r['train_hours']),
                f"{f(r['first_epoch_loss'], 4)} → {f(r['last_epoch_loss'], 4)}",
                f"{f(r['peak_allocated_MiB'], 1)} / {f(r['peak_reserved_MiB'], 1)}",
                f"`{r['initial_state_sha256'][:12]}...`",
                f"`{r['weights_sha256'][:12]}...`",
            ]
            for r in train_rows
        ],
    )
    add('![训练loss](training_loss.png)')
    add('')
    add('[冻结协议](protocol.json) · [训练摘要](training_summary.csv) · [启动核对](audit/launch_checks.json)')
    add('')
    add('## 三种子汇总：AP_R40（均值 ± 样本标准差）')
    add('')
    ap_body = []
    for scope in GROUPS:
        for cls in CLASSES:
            r0 = slookup['plain', scope, cls]
            r1 = slookup['uniform_dropout', scope, cls]
            r2 = slookup['A2_nofilter', scope, cls]
            d21 = dlookup['uniform_dropout', scope, cls]
            ap_body.append([
                scope,
                cls,
                f"{f(r0['ap_mean'])} ± {f(r0['ap_sd'])}",
                f"{f(r1['ap_mean'])} ± {f(r1['ap_sd'])}",
                f"{f(r2['ap_mean'])} ± {f(r2['ap_sd'])}",
                f"{float(d21['mean_delta_pp']):+.2f} ± {f(d21['sd_delta_pp'])}",
                f"{d21['improved_seeds']}/3",
            ])
    table(['独立口径', '类别', 'plain AP', 'uniform_dropout AP', 'A2_nofilter AP', 'Δ(A2−dropout) pp', '胜出种子'], ap_body)

    add('## 三种子汇总：同召回 FP@R 与固定 0.3 Precision/Recall')
    add('')
    fp_body = []
    for scope in GROUPS:
        for cls in CLASSES:
            r0 = slookup['plain', scope, cls]
            r1 = slookup['uniform_dropout', scope, cls]
            r2 = slookup['A2_nofilter', scope, cls]
            def fmt_fp(r):
                if int(r['fp_at_R_available_seeds']) < 3:
                    return f"N/A ({r['fp_at_R_available_seeds']}/3可达)"
                return f"{f(r['fp_at_R_mean'], 1)} ± {f(r['fp_at_R_sd'], 1)}"
            fp_body.append([
                scope,
                cls,
                f"{f(100.0 * float(r0['reference_recall_mean']))}%",
                fmt_fp(r0),
                fmt_fp(r1),
                fmt_fp(r2),
                f"{f(100.0 * float(r2['Recall_at03_mean']))}% / {f(100.0 * float(r2['Precision_at03_mean']))}%",
            ])
    table(['独立口径', '类别', '参考Recall', 'plain FP@R', 'dropout FP@R', 'A2_nofilter FP@R', 'A2@0.3 Rec/Prec'], fp_body)

    add('## 逐种子明细（full_clean3769 与 lidar16_fixed500）')
    add('')
    seed_body = []
    for scope in ['full_clean3769', 'lidar16_fixed500']:
        for cls in CLASSES:
            for seed in SEEDS:
                a0 = plookup[seed, 'plain', scope, cls]
                a1 = plookup[seed, 'uniform_dropout', scope, cls]
                a2 = plookup[seed, 'A2_nofilter', scope, cls]
                seed_body.append([
                    scope,
                    cls,
                    seed,
                    f(a0['ap_r40']),
                    f(a1['ap_r40']),
                    f(a2['ap_r40']),
                    f"{float(a2['ap_r40']) - float(a0['ap_r40']):+.2f}",
                    f"{float(a2['ap_r40']) - float(a1['ap_r40']):+.2f}",
                ])
    table(['口径', '类别', '种子', 'plain AP', 'dropout AP', 'A2 AP', 'A2−plain', 'A2−dropout'], seed_body)

    add('## 冻结通过门槛判定（3 种子）')
    add('')
    table(
        ['条件', '类别', '观测均值Δ (pp)', '提升种子', '门槛', '通过'],
        [
            [g['criterion'], g['class_name'], f"{g['observed_mean_delta']:+.2f}", f"{g['improved_seeds']}/3", f">= {g['threshold']:+.1f}", g['passed']]
            for g in gates['criteria']
        ],
    )
    add('总判定：`' + json.dumps(gates['arm_pass'], ensure_ascii=False) + '`。')
    add('')
    add('## 边界与文件')
    add('')
    add('- [per_seed_metrics.csv](per_seed_metrics.csv) · [summary_3seed.csv](summary_3seed.csv) · [paired_deltas_3seed.csv](paired_deltas_3seed.csv) · [gate_decisions.json](gate_decisions.json) · [training_summary.csv](training_summary.csv) · [STATUS_REVIEW.md](STATUS_REVIEW.md)。')
    add('- 完成后停止，未启动 Step 5 或其它新训练任务。')
    add('')
    (OUT / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')

    rev = [
        '# PointPillars A2_nofilter 三种子完成状态与审核结论',
        '',
        '`seed=667` 与 `seed=668` 80 epoch 训练完成，9 模型三组对称评测已收口。',
        '',
        '冻结门槛总判定：`' + json.dumps(gates['arm_pass'], ensure_ascii=False) + '`',
        '',
        '| 组 | 正常 3769 (Car / Ped / Cyc) AP | 均匀 25% (Car / Ped / Cyc) AP | 16 线 500 (Car / Ped / Cyc) AP |',
        '| --- | --- | --- | --- |',
    ]
    for arm in ARMS:
        c1 = ' / '.join(f"{f(slookup[arm, 'full_clean3769', c]['ap_mean'])}±{f(slookup[arm, 'full_clean3769', c]['ap_sd'])}" for c in CLASSES)
        c2 = ' / '.join(f"{f(slookup[arm, 'uniform25_fixed500', c]['ap_mean'])}±{f(slookup[arm, 'uniform25_fixed500', c]['ap_sd'])}" for c in CLASSES)
        c3 = ' / '.join(f"{f(slookup[arm, 'lidar16_fixed500', c]['ap_mean'])}±{f(slookup[arm, 'lidar16_fixed500', c]['ap_sd'])}" for c in CLASSES)
        rev.append(f'| {arm} | {c1} | {c2} | {c3} |')
    rev.extend(['', '完整均值±SD、逐种子明细、FP@R 与边界说明见 [REPORT.md](REPORT.md)。', ''])
    (OUT / 'STATUS_REVIEW.md').write_text('\n'.join(rev), encoding='utf-8')
    atomic_json(
        OUT / 'report_complete.json',
        dict(
            complete=True,
            per_seed_rows=len(per_seed),
            summary_rows=len(summary),
            step5_started=False,
            additional_second_seeds_started=False,
            sources=sources(['report.py']),
        ),
    )
    print('REPORT COMPLETE', len(summary), flush=True)


if __name__ == '__main__':
    main()