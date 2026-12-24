"""Generate 3-seed SECONDNet report, dual-architecture error-bar plots, and upgrade paper LaTeX tables."""
from common import *
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def fmt(v, digits=2):
    if v == '' or v is None:
        return 'N/A'
    return f'{float(v):.{digits}f}'


def signed(v, digits=2):
    if v == '' or v is None:
        return 'N/A'
    x = float(v)
    return f'+{x:.{digits}f}' if x >= 0 else f'{x:.{digits}f}'


def build_training_summary():
    rows = []
    # Also include seed 666 reference rows
    s1_train = {r['arm']: r for r in read_csv(SEC666_S1 / 'training_summary.csv')}
    for arm in ARMS:
        r = s1_train[arm]
        rows.append(dict(
            seed=666, arm=arm, architecture='SECONDNet', epochs=80, updates=74240,
            train_hours=float(r['train_hours']), first_epoch_loss=float(r['first_epoch_loss']),
            last_epoch_loss=float(r['last_epoch_loss']), peak_allocated_MiB=float(r['peak_allocated_MiB']),
            peak_reserved_MiB=float(r['peak_reserved_MiB']), empty_gt_exposures=0,
            initial_state_sha256=r['initial_state_sha256'], weights_sha256=r['weights_sha256'],
        ))
    for seed, arm in RUN_ORDER:
        folder = OUT / f'training/seed{seed}_{arm}'
        meta = json.loads((folder / 'complete.json').read_text(encoding='utf-8'))
        ep_rows = read_csv(folder / 'epochs.csv')
        rows.append(dict(
            seed=seed, arm=arm, architecture='SECONDNet', epochs=80, updates=74240,
            train_hours=sum(float(x['seconds']) for x in ep_rows) / 3600.0,
            first_epoch_loss=float(ep_rows[0]['mean_loss']),
            last_epoch_loss=float(ep_rows[-1]['mean_loss']),
            peak_allocated_MiB=max(float(x['peak_allocated_MiB']) for x in ep_rows),
            peak_reserved_MiB=max(float(x['peak_reserved_MiB']) for x in ep_rows),
            empty_gt_exposures=sum(int(x['empty_GT_frames']) for x in ep_rows),
            initial_state_sha256=meta['initial_state_sha256'],
            weights_sha256=meta['weights_sha256'],
        ))
    write_csv(OUT / 'training_summary.csv', rows)
    return rows


def make_plots(pp, sec, sec_pareto, pp_pareto, lat):
    plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9, 'legend.fontsize': 8})
    cond_labels = ['Clean-64', '32-Beam', '16-Beam', 'Range-Decay']
    x = np.arange(len(CONDITIONS))

    # Fig 1: Dual 3-seed mean +- SD OOD AP_R40
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2), sharex=True)
    pp_series = [
        ('plain', 'Raw', '#7f8c8d', '--', 'PP Plain Raw'),
        ('uniform_dropout', 'Raw', '#e67e22', '--', 'PP Dropout Raw'),
        ('A2_nofilter', 'Raw', '#2980b9', '-', 'PP A2_nofilter Raw'),
        ('A2_nofilter', 'SoftFusion_2D', '#16a085', '-', 'PP A2 + SoftFusion_2D'),
    ]
    sec_series = [
        ('S0_plain', 'Raw', '#7f8c8d', '--', 'SECOND S0_plain Raw'),
        ('S1_uniform_dropout', 'Raw', '#e67e22', '--', 'SECOND S1_dropout Raw'),
        ('S2_A2_nofilter', 'Raw', '#2980b9', '-', 'SECOND S2_A2 Raw'),
        ('S2_A2_nofilter', 'SoftFusion_2D', '#8e44ad', '-', 'SECOND S2 + SoftFusion_2D'),
    ]
    for c, cls in enumerate(CLASSES):
        ax = axes[0, c]
        for arm, meth, col, ls, lbl in pp_series:
            y = [float(pp[(arm, cond, meth, cls)]['ap_mean']) for cond in CONDITIONS]
            sd = [float(pp[(arm, cond, meth, cls)]['ap_sd']) for cond in CONDITIONS]
            ax.errorbar(x, y, yerr=sd, color=col, linestyle=ls, marker='o', capsize=3, linewidth=1.8, label=lbl)
        ax.set_title(f'PointPillars (3-seed mean±SD) — {cls}')
        ax.set_ylabel('Mod. 3D AP_R40 (%)')
        ax.grid(alpha=0.25)
        if c == 2:
            ax.legend(loc='lower left', frameon=True)

        ax2 = axes[1, c]
        for arm, meth, col, ls, lbl in sec_series:
            y = [float(sec[(arm, cond, meth, cls)]['ap_mean']) for cond in CONDITIONS]
            sd = [float(sec[(arm, cond, meth, cls)]['ap_sd']) for cond in CONDITIONS]
            ax2.errorbar(x, y, yerr=sd, color=col, linestyle=ls, marker='s', capsize=3, linewidth=1.8, label=lbl)
        ax2.set_title(f'SECONDNet (3-seed mean±SD) — {cls}')
        ax2.set_ylabel('Mod. 3D AP_R40 (%)')
        ax2.set_xticks(x)
        ax2.set_xticklabels(cond_labels, rotation=15)
        ax2.grid(alpha=0.25)
        if c == 2:
            ax2.legend(loc='lower left', frameon=True)

    fig.suptitle('Full 3,769-Frame Physical Sparsity OOD Benchmark: Dual-Architecture 3-Seed Mean ± SD', fontsize=12, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ('png', 'svg'):
        fig.savefig(OUT / f'plots/fig1_full3769_ood_ap.{ext}', dpi=300)
    plt.close(fig)

    # Fig 2: Post-processing ablation on 16-beam (both 3-seed)
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 6.8), sharex=True)
    bar_w = 0.35
    xm = np.arange(len(METHODS))
    mlbls = ['Raw', 'TempScale\nOOF', 'HardVeto\n2D', 'SoftFusion\n2D']
    cols = ['#7f8c8d', '#95a5a6', '#c0392b', '#16a085']
    for c, cls in enumerate(CLASSES):
        ax = axes[0, c]
        pp_ap = [float(pp[('A2_nofilter', 'lidar16', m, cls)]['ap_mean']) for m in METHODS]
        pp_sd = [float(pp[('A2_nofilter', 'lidar16', m, cls)]['ap_sd']) for m in METHODS]
        sec_ap = [float(sec[('S2_A2_nofilter', 'lidar16', m, cls)]['ap_mean']) for m in METHODS]
        sec_sd = [float(sec[('S2_A2_nofilter', 'lidar16', m, cls)]['ap_sd']) for m in METHODS]
        ax.bar(xm - bar_w / 2, pp_ap, yerr=pp_sd, capsize=2.5, width=bar_w, color=cols, alpha=0.85, edgecolor='black', linewidth=0.5, label='PP A2 (3-seed)')
        ax.bar(xm + bar_w / 2, sec_ap, yerr=sec_sd, capsize=2.5, width=bar_w, color=cols, alpha=0.50, hatch='//', edgecolor='black', linewidth=0.5, label='SECOND S2 (3-seed)')
        ax.set_title(f'16-Beam AP_R40 — {cls}')
        ax.set_ylabel('AP_R40 (%)')
        ax.grid(axis='y', alpha=0.25)
        if c == 0:
            ax.legend(loc='best')

        ax2 = axes[1, c]
        pp_rec = [float(pp[('A2_nofilter', 'lidar16', m, cls)]['max_recall_pct_mean']) for m in METHODS]
        sec_rec = [float(sec[('S2_A2_nofilter', 'lidar16', m, cls)]['max_recall_pct_mean']) for m in METHODS]
        ax2.bar(xm - bar_w / 2, pp_rec, width=bar_w, color=cols, alpha=0.85, edgecolor='black', linewidth=0.5, label='PP A2 Max Recall')
        ax2.bar(xm + bar_w / 2, sec_rec, width=bar_w, color=cols, alpha=0.50, hatch='//', edgecolor='black', linewidth=0.5, label='SECOND S2 Max Recall')
        ax2.set_title(f'16-Beam Max Achievable Recall — {cls}')
        ax2.set_ylabel('Max Recall (%)')
        ax2.set_xticks(xm)
        ax2.set_xticklabels(mlbls)
        ax2.grid(axis='y', alpha=0.25)
        if c == 0:
            ax2.legend(loc='best')

    fig.suptitle('Post-Processing Ablation on 16-Beam Full 3,769 Frames (Both 3-Seed Mean ± SD)', fontsize=11.5, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    for ext in ('png', 'svg'):
        fig.savefig(OUT / f'plots/fig2_fusion_ablation_recall_fp.{ext}', dpi=300)
    plt.close(fig)

    # Fig 3: Pareto & Latency
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    var_names = {
        'frcnn_mv3_800_fp32': 'FRCNN-800 FP32',
        'frcnn_mv3_800_fp16': 'FRCNN-800 FP16',
        'frcnn_mv3_320_fp32': 'FRCNN-320 FP32',
        'ssdlite_mv3_320_fp32': 'SSDLite-320 FP32',
    }
    pp_pts = sorted([r for r in pp_pareto if r['arch'] == 'pp_A2_3seed' and r['method'] == 'SoftFusion_2D' and r['condition'] == 'lidar16'], key=lambda r: float(r['cam_2d_mean_ms']))
    sec_pts = sorted([r for r in sec_pareto if r['method'] == 'SoftFusion_2D' and r['condition'] == 'lidar16'], key=lambda r: float(r['cam_2d_mean_ms']))
    ax1.plot([float(r['cam_2d_mean_ms']) for r in pp_pts], [float(r['mean_3cls_ap']) for r in pp_pts], marker='o', color='#16a085', lw=1.8, label='PP A2 (3-seed) + 2D SoftFusion')
    ax1.errorbar([float(r['cam_2d_mean_ms']) for r in sec_pts], [float(r['mean_3cls_ap_mean']) for r in sec_pts],
                 yerr=[float(r['mean_3cls_ap_sd']) for r in sec_pts], marker='s', capsize=3, color='#8e44ad', lw=1.8, label='SECOND S2 (3-seed) + 2D SoftFusion')
    for r in sec_pts:
        ax1.annotate(var_names[r['cam_variant']], (float(r['cam_2d_mean_ms']), float(r['mean_3cls_ap_mean'])),
                     textcoords='offset points', xytext=(4, 5), fontsize=7.5)
    for r in pp_pts:
        ax1.annotate(var_names[r['cam_variant']], (float(r['cam_2d_mean_ms']), float(r['mean_3cls_ap'])),
                     textcoords='offset points', xytext=(4, 5), fontsize=7.5)
    ax1.set_title('2D Detector Latency vs. 16-Beam 3-Class Mean AP (3,769 Frames)')
    ax1.set_xlabel('2D Detector Mean Latency (ms/frame, RTX 3060)')
    ax1.set_ylabel('16-Beam 3-Class Mean AP_R40 (%)')
    ax1.grid(alpha=0.25)
    ax1.legend(loc='lower right')

    bars_x = np.arange(len(CAM_VARIANTS))
    t2d = [lat['cam_2d'][v]['total_mean_ms'] for v in CAM_VARIANTS]
    tfus = [lat['fusion_cpu']['total_mean_ms']] * len(CAM_VARIANTS)
    tpp = [lat['det_3d']['pp_A2_nofilter__full_clean3769']['total_mean_ms']] * len(CAM_VARIANTS)
    tsec = [lat['det_3d']['second_S2_A2_nofilter__full_clean3769']['total_mean_ms']] * len(CAM_VARIANTS)
    w = 0.34
    ax2.bar(bars_x - w / 2, tpp, w, label='PP 3D (Clean)', color='#2980b9')
    ax2.bar(bars_x - w / 2, t2d, w, bottom=tpp, label='2D Branch', color='#e67e22')
    ax2.bar(bars_x - w / 2, tfus, w, bottom=np.array(tpp) + np.array(t2d), label='CPU Proj+Assoc', color='#2ecc71')
    ax2.bar(bars_x + w / 2, tsec, w, label='SECOND 3D (Clean)', color='#8e44ad')
    ax2.bar(bars_x + w / 2, t2d, w, bottom=tsec, color='#e67e22')
    ax2.bar(bars_x + w / 2, tfus, w, bottom=np.array(tsec) + np.array(t2d), color='#2ecc71')
    ax2.axhline(33.3, color='red', linestyle=':', linewidth=1.2, label='30 FPS (33.3 ms)')
    ax2.set_title('End-to-End Sequential Latency Breakdown (Clean-64)')
    ax2.set_ylabel('Latency (ms/frame)')
    ax2.set_xticks(bars_x)
    ax2.set_xticklabels([var_names[v] for v in CAM_VARIANTS], rotation=15)
    ax2.grid(axis='y', alpha=0.25)
    ax2.legend(loc='upper right', fontsize=7.5)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(OUT / f'plots/fig3_latency_pareto.{ext}', dpi=300)
    plt.close(fig)

    # Fig 4: Clean Cyclist vs 16-beam Mean AP (both 3-seed)
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    pts = [
        ('pp', 'plain', 'Raw', 'o', '#7f8c8d', 'PP Plain Raw (3s)'),
        ('pp', 'uniform_dropout', 'Raw', 'o', '#e67e22', 'PP Dropout Raw (3s)'),
        ('pp', 'A2_nofilter', 'Raw', 'o', '#2980b9', 'PP A2 Raw (3s)'),
        ('pp', 'A2_nofilter', 'SoftFusion_2D', '*', '#16a085', 'PP A2 + SoftFusion (3s)'),
        ('second', 'S0_plain', 'Raw', 's', '#7f8c8d', 'SECOND S0 Raw (3s)'),
        ('second', 'S1_uniform_dropout', 'Raw', 's', '#e67e22', 'SECOND S1 Raw (3s)'),
        ('second', 'S2_A2_nofilter', 'Raw', 's', '#2980b9', 'SECOND S2 Raw (3s)'),
        ('second', 'S2_A2_nofilter', 'SoftFusion_2D', 'D', '#8e44ad', 'SECOND S2 + SoftFusion (3s)'),
    ]
    coords = {}
    for arch, arm, meth, mk, col, lbl in pts:
        tbl = pp if arch == 'pp' else sec
        xc = float(tbl[(arm, 'full_clean3769', meth, 'Cyclist')]['ap_mean'])
        y16 = float(np.mean([float(tbl[(arm, 'lidar16', meth, cls)]['ap_mean']) for cls in CLASSES]))
        coords[(arch, arm, meth)] = (xc, y16)
        ax.scatter([xc], [y16], marker=mk, s=130 if mk == '*' else 80, color=col, edgecolor='black', linewidth=0.7, zorder=3)
        ax.annotate(lbl, (xc, y16), textcoords='offset points', xytext=(5, 4), fontsize=7.8)
    ax.annotate('', xy=coords[('pp', 'A2_nofilter', 'SoftFusion_2D')], xytext=coords[('pp', 'A2_nofilter', 'Raw')], arrowprops=dict(arrowstyle='->', color='#16a085', lw=2.0))
    ax.annotate('', xy=coords[('second', 'S2_A2_nofilter', 'SoftFusion_2D')], xytext=coords[('second', 'S2_A2_nofilter', 'Raw')], arrowprops=dict(arrowstyle='->', color='#8e44ad', lw=2.0))
    ax.set_title('Clean Cyclist AP vs. 16-Beam 3-Class Mean AP (Both 3-Seed Mean, 3,769 Frames)')
    ax.set_xlabel('Clean-64 Cyclist Moderate 3D AP_R40 (%)')
    ax.set_ylabel('16-Beam Mean 3-Class AP_R40 (%)')
    ax.grid(alpha=0.25)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(OUT / f'plots/fig4_clean_cyclist_recovery.{ext}', dpi=300)
    plt.close(fig)


def generate_upgraded_latex_tables(pp, sec, pp_deltas, sec_deltas, sec_pareto, pp_pareto):
    # Tab 1: Dual-architecture 3-seed mean +- SD
    t1 = [
        r'\begin{table*}[t]',
        r'\centering',
        r'\caption{Full 3,769-frame KITTI validation Moderate 3D $\text{AP}_{R40}$ (\%) across four physical sparsity regimes. Both PointPillars (PP) and SECONDNet report 3-seed sample mean$\pm$SD ($\text{ddof}=1$, seeds 666/667/668). $\Delta_{\text{Arm}} = \text{A2\_nofilter} - \text{Uniform Dropout}$; $\Delta_{\text{Tot}} = (\text{A2\_nofilter} + \text{SoftFusion}) - \text{Plain}$.}',
        r'\label{tab:main_3769}',
        r'\setlength{\tabcolsep}{4.3pt}',
        r'\renewcommand{\arraystretch}{1.12}',
        r'\resizebox{\textwidth}{!}{%',
        r'\begin{tabular}{llccccccc}',
        r'\toprule',
        r'\textbf{Architecture} & \textbf{Condition} & \textbf{Class} & \textbf{Plain Raw} & \textbf{Dropout Raw} & \textbf{A2\_nofilter Raw} & \textbf{A2 + SoftFusion} & $\Delta_{\text{Arm}}$ & $\Delta_{\text{Tot}}$ \\',
        r'\midrule',
    ]
    cond_disp = {'full_clean3769': 'Clean-64', 'lidar32': '32-Beam', 'lidar16': '16-Beam', 'range_decay': 'Range-Decay'}
    cls_disp = {'Car': 'Car', 'Pedestrian': 'Ped.', 'Cyclist': 'Cyc.'}
    for arch_lbl, tbl, arms, dtbl, d_arm_key, d_tot_key in [
        ('PointPillars (3-seed)', pp, ('plain', 'uniform_dropout', 'A2_nofilter'), pp_deltas, 'A2_Raw_vs_dropout_Raw', 'A2_SoftFusion_vs_plain_Raw'),
        ('SECONDNet (3-seed)', sec, ('S0_plain', 'S1_uniform_dropout', 'S2_A2_nofilter'), sec_deltas, 'S2_Raw_vs_S1_Raw', 'S2_SoftFusion_vs_S0_Raw'),
    ]:
        for cix, cond in enumerate(CONDITIONS):
            for kix, cls in enumerate(CLASSES):
                p_r = tbl[(arms[0], cond, 'Raw', cls)]
                d_r = tbl[(arms[1], cond, 'Raw', cls)]
                a_r = tbl[(arms[2], cond, 'Raw', cls)]
                a_s = tbl[(arms[2], cond, 'SoftFusion_2D', cls)]
                vals = [float(p_r['ap_mean']), float(d_r['ap_mean']), float(a_r['ap_mean']), float(a_s['ap_mean'])]
                b_idx = int(np.argmax(vals))
                cells = [f"{fmt(r['ap_mean'])}$\\pm${fmt(r['ap_sd'])}" for r in (p_r, d_r, a_r, a_s)]
                cells[b_idx] = r'\textbf{' + cells[b_idx] + '}'
                da = signed(dtbl[(d_arm_key, cond, cls)]['ap_delta_mean']).replace('+', '$+$').replace('-', '$-$')
                dt = signed(dtbl[(d_tot_key, cond, cls)]['ap_delta_mean']).replace('+', '$+$').replace('-', '$-$')
                prefix_a = rf'\multirow{{12}}{{*}}{{{arch_lbl}}}' if (cix == 0 and kix == 0) else ''
                prefix_c = rf'\multirow{{3}}{{*}}{{{cond_disp[cond]}}}' if kix == 0 else ''
                t1.append(f" {prefix_a} & {prefix_c} & {cls_disp[cls]} & {' & '.join(cells)} & {da} & {dt} \\\\")
            if cix < len(CONDITIONS) - 1:
                t1.append(r'\cmidrule(lr){2-9}')
        if arch_lbl.startswith('PointPillars'):
            t1.append(r'\midrule')
    t1.extend([r'\bottomrule', r'\end{tabular}%', r'}', r'\end{table*}'])

    # Tab 3: Posthoc baseline comparison (3-seed means for both)
    t3 = [
        r'\begin{table*}[t]',
        r'\centering',
        r"""\caption{Zero-training post-processing baseline comparison on all 3,769 KITTI val frames using A2\_nofilter (PP 3-seed mean) and S2\_A2\_nofilter (SECONDNet 3-seed mean) with Faster R-CNN MobileNetV3-Large FPN (800\,px, FP32). Each cell shows $\text{AP}_{R40}$ / MaxRecall (\%) / FP@R / 10-bin ECE. HardVeto\_2D yields ``N/A'' in FP@R when discarding unmatched 2D candidates caps recall below the Plain $\text{score}\ge 0.3$ reference.}""",
        r'\label{tab:posthoc_ablation}',
        r'\setlength{\tabcolsep}{4.0pt}',
        r'\renewcommand{\arraystretch}{1.12}',
        r'\resizebox{\textwidth}{!}{%',
        r'\begin{tabular}{lllcccc}',
        r'\toprule',
        r'\textbf{Arch / Arm} & \textbf{Cond.} & \textbf{Class} & \textbf{Raw} & \textbf{TempScale\_OOF} & \textbf{HardVeto\_2D} & \textbf{SoftFusion\_2D (Ours)} \\',
        r'\midrule',
    ]
    for albl, tbl, arm in [('PP A2 (3-seed)', pp, 'A2_nofilter'), ('SECOND S2 (3-seed)', sec, 'S2_A2_nofilter')]:
        for cix, cond in enumerate(['full_clean3769', 'lidar16']):
            for kix, cls in enumerate(CLASSES):
                recs = [tbl[(arm, cond, m, cls)] for m in METHODS]
                aps = [float(r['ap_mean']) for r in recs]
                mrs = [float(r['max_recall_pct_mean']) for r in recs]
                fprs = [float(r['fp_at_r_mean']) if int(r['fp_at_r_avail_seeds']) == 3 and r['fp_at_r_mean'] != '' else float('inf') for r in recs]
                eces = [float(r['ece_mean']) for r in recs]
                b_ap = max(aps)
                b_mr = max(mrs)
                b_fp = min(fprs)
                b_ec = min(eces)
                cells = []
                for idx, r in enumerate(recs):
                    s_ap = fmt(r['ap_mean'])
                    if abs(aps[idx] - b_ap) < 1e-6:
                        s_ap = r'\textbf{' + s_ap + '}'
                    s_mr = fmt(r['max_recall_pct_mean'], 1)
                    if abs(mrs[idx] - b_mr) < 1e-6:
                        s_mr = r'\textbf{' + s_mr + '}'
                    if int(r['fp_at_r_avail_seeds']) == 3 and r['fp_at_r_mean'] != '':
                        s_fp = f'{float(r["fp_at_r_mean"]):.0f}'
                        if abs(fprs[idx] - b_fp) < 1e-6:
                            s_fp = r'\textbf{' + s_fp + '}'
                    else:
                        s_fp = 'N/A'
                    s_ec = fmt(r['ece_mean'], 3)
                    if abs(eces[idx] - b_ec) < 1e-6:
                        s_ec = r'\textbf{' + s_ec + '}'
                    cells.append(f'{s_ap} / {s_mr} / {s_fp} / {s_ec}')
                pa = rf'\multirow{{6}}{{*}}{{{albl}}}' if (cix == 0 and kix == 0) else ''
                pc = rf'\multirow{{3}}{{*}}{{{cond_disp[cond]}}}' if kix == 0 else ''
                t3.append(f" {pa} & {pc} & {cls_disp[cls]} & {' & '.join(cells)} \\\\")
            if cix == 0:
                t3.append(r'\cmidrule(lr){2-7}')
        if albl.startswith('PP'):
            t3.append(r'\midrule')
    t3.extend([r'\bottomrule', r'\end{tabular}%', r'}', r'\end{table*}'])

    # Tab 4: Pareto table (3-seed for both)
    var_names = {
        'frcnn_mv3_800_fp32': 'FRCNN-MV3-800 FP32',
        'frcnn_mv3_800_fp16': 'FRCNN-MV3-800 FP16',
        'frcnn_mv3_320_fp32': 'FRCNN-MV3-320 FP32',
        'ssdlite_mv3_320_fp32': 'SSDLite-MV3-320 FP32',
    }
    pp_map = {(r['condition'], r['cam_variant']): r for r in pp_pareto if r['arch'] == 'pp_A2_3seed' and r['method'] == 'SoftFusion_2D'}
    sec_map = {(r['condition'], r['cam_variant']): r for r in sec_pareto if r['method'] == 'SoftFusion_2D'}
    t4 = [
        r'\begin{table*}[t]',
        r'\centering',
        r'\caption{RTX 3060 12\,GB batch-1 latency (100 frames $\times$ 3 repeats after warmup) and 3,769-frame speed--accuracy Pareto under SoftFusion\_2D (both architectures 3-seed mean). CPU projection + association adds only 1.44\,ms mean (3.66\,ms P95). Standalone 3D mean latencies are 28.01\,ms (PP Clean), 24.75\,ms (PP 16-Beam), 40.65\,ms (SECOND Clean), and 35.84\,ms (SECOND 16-Beam). Analytical parallel bound is $\max(T_{3\text{D}}, T_{2\text{D}}) + T_{\text{fus}}$.}',
        r'\label{tab:latency_pareto}',
        r'\setlength{\tabcolsep}{4.3pt}',
        r'\renewcommand{\arraystretch}{1.12}',
        r'\resizebox{\textwidth}{!}{%',
        r'\begin{tabular}{lllcccccc}',
        r'\toprule',
        r'\textbf{Arch / Arm} & \textbf{Cond.} & \textbf{2D Detector Variant} & \textbf{2D Mean / P95 (ms)} & \textbf{Seq. Total (ms / FPS)} & \textbf{Par. Est. (ms / FPS)} & \textbf{Car / Ped / Cyc AP (\%)} & \textbf{Mean 3-Cls AP (\%)} \\',
        r'\midrule',
    ]
    for arch_lbl, rmap, is_sec in [('PP A2 (3-seed)', pp_map, False), ('SECOND S2 (3-seed)', sec_map, True)]:
        for cix, cond in enumerate(['full_clean3769', 'lidar16']):
            for vix, var in enumerate(CAM_VARIANTS):
                r = rmap[(cond, var)]
                t2d = f"{float(r['cam_2d_mean_ms']):.2f} / {float(r['cam_2d_p95_ms']):.2f}"
                seq = float(r['seq_total_ms'])
                par = float(r['parallel_est_ms'])
                seq_s = f"{seq:.1f} / {1000.0/seq:.1f}"
                par_s = f"{par:.1f} / {1000.0/par:.1f}"
                if var == 'frcnn_mv3_320_fp32':
                    t2d = r'\textbf{' + t2d + '}'
                    seq_s = r'\textbf{' + seq_s + '}'
                if is_sec:
                    cls_s = f"{float(r['car_ap_mean']):.2f} / {float(r['ped_ap_mean']):.2f} / {float(r['cyc_ap_mean']):.2f}"
                    m_s = f"{float(r['mean_3cls_ap_mean']):.2f}$\\pm${float(r['mean_3cls_ap_sd']):.2f}"
                else:
                    cls_s = f"{float(r['car_ap']):.2f} / {float(r['ped_ap']):.2f} / {float(r['cyc_ap']):.2f}"
                    m_s = f"{float(r['mean_3cls_ap']):.2f}"
                if var == PRIMARY_CAM:
                    m_s = r'\textbf{' + m_s + '}'
                pa = rf'\multirow{{8}}{{*}}{{{arch_lbl}}}' if (cix == 0 and vix == 0) else ''
                pc = rf'\multirow{{4}}{{*}}{{{cond_disp[cond]}}}' if vix == 0 else ''
                t4.append(f" {pa} & {pc} & {var_names[var]} & {t2d} & {seq_s} & {par_s} & {cls_s} & {m_s} \\\\")
            if cix == 0:
                t4.append(r'\cmidrule(lr){2-8}')
        if not is_sec:
            t4.append(r'\midrule')
    t4.extend([r'\bottomrule', r'\end{tabular}%', r'}', r'\end{table*}'])

    return '\n'.join(t1) + '\n', '\n'.join(t3) + '\n', '\n'.join(t4) + '\n'


def update_paper_artifacts(t1, t3, t4, sec, sec_deltas):
    notes = [
        '# SECONDNet 3-Seed Paper Upgrade Log',
        '',
        'Upgraded LaTeX tables (`tab1_main_3769.tex`, `tab3_posthoc_ablation.tex`, `tab4_latency_pareto.tex`) and `figures/fig1..fig4.png` have been written with full 3-seed SECONDNet (`666, 667, 668`) results.',
        '',
        '## Key SECONDNet 3-Seed Numbers for `main.tex` Prose Verification',
        '',
        '| Condition | Class | S0 Raw | S1 Dropout Raw | S2_A2 Raw | S2 + SoftFusion | Δ(S2 Raw − S1 Raw) | Δ(S2 Soft − S0 Raw) |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for cond in CONDITIONS:
        for cls in CLASSES:
            s0 = sec[('S0_plain', cond, 'Raw', cls)]
            s1 = sec[('S1_uniform_dropout', cond, 'Raw', cls)]
            s2 = sec[('S2_A2_nofilter', cond, 'Raw', cls)]
            sf = sec[('S2_A2_nofilter', cond, 'SoftFusion_2D', cls)]
            d1 = sec_deltas[('S2_Raw_vs_S1_Raw', cond, cls)]
            d0 = sec_deltas[('S2_SoftFusion_vs_S0_Raw', cond, cls)]
            notes.append(
                f"| `{cond}` | {cls} | {fmt(s0['ap_mean'])}±{fmt(s0['ap_sd'])} | {fmt(s1['ap_mean'])}±{fmt(s1['ap_sd'])} | "
                f"{fmt(s2['ap_mean'])}±{fmt(s2['ap_sd'])} | {fmt(sf['ap_mean'])}±{fmt(sf['ap_sd'])} | "
                f"{signed(d1['ap_delta_mean'])} ({d1['ap_pos_seeds']}/3) | {signed(d0['ap_delta_mean'])} ({d0['ap_pos_seeds']}/3) |"
            )
    log_text = '\n'.join(notes) + '\n'

    for pdir in [PAPER_SCRATCH, PAPER_MIRROR]:
        if pdir.exists():
            (pdir / 'tables/tab1_main_3769.tex').write_text(t1, encoding='utf-8')
            (pdir / 'tables/tab3_posthoc_ablation.tex').write_text(t3, encoding='utf-8')
            (pdir / 'tables/tab4_latency_pareto.tex').write_text(t4, encoding='utf-8')
            for fn in ['fig1_full3769_ood_ap.png', 'fig2_fusion_ablation_recall_fp.png', 'fig3_latency_pareto.png', 'fig4_clean_cyclist_recovery.png']:
                shutil.copy2(OUT / 'plots' / fn, pdir / 'figures' / fn)
            (pdir / 'PAPER_3SEED_UPGRADE_LOG.md').write_text(log_text, encoding='utf-8')


def run():
    freeze()
    assert json.loads((OUT / 'evaluation_complete.json').read_text(encoding='utf-8'))['complete']
    src = sources(['common.py', 'report_and_update_paper.py'])
    tr_rows = build_training_summary()

    pp = {(r['arm'], r['condition'], r['method'], r['class_name']): r for r in read_csv(STEP5 / 'summary_pp_3seed_3769.csv')}
    pp_deltas = {(r['comparison'], r['condition'], r['class_name']): r for r in read_csv(STEP5 / 'paired_deltas_3769.csv') if r['arch'] == 'pp_3seed'}
    sec = {(r['arm'], r['condition'], r['method'], r['class_name']): r for r in read_csv(OUT / 'summary_second_3seed_3769.csv')}
    sec_deltas = {(r['comparison'], r['condition'], r['class_name']): r for r in read_csv(OUT / 'paired_deltas_second_3seed_3769.csv')}
    sec_pareto = read_csv(OUT / 'camera_pareto_second_3seed_3769.csv')
    pp_pareto = read_csv(STEP5 / 'camera_pareto_summary_3769.csv')
    lat = json.loads((STEP5 / 'latency_summary.json').read_text(encoding='utf-8'))

    make_plots(pp, sec, sec_pareto, pp_pareto, lat)
    t1, t3, t4 = generate_upgraded_latex_tables(pp, sec, pp_deltas, sec_deltas, sec_pareto, pp_pareto)
    update_paper_artifacts(t1, t3, t4, sec, sec_deltas)

    off = json.loads((OUT / 'audit/official_ap_checks.json').read_text(encoding='utf-8'))
    rep666 = read_csv(OUT / 'audit/seed666_replay_checks.csv')

    lines = [
        '# SECONDNet 3-Seed Symmetric Replication & Full 3,769-Frame Evaluation Report\n',
        f'- **Workspace**: `{OUT}`' + (f' (mirror: `{WIN_OUT}`)' if WIN_OUT else ''),
        f'- **Trained Models**: 6 new runs (`seeds 667, 668` × `S0_plain, S1_uniform_dropout, S2_A2_nofilter`), 80 epochs / 74,240 updates each, merged symmetrically with `seed 666`.',
        f'- **Integrity Checks**: `{off["count"]}` upstream `keval.eval_class` checks exact (max abs diff `{max(x["max_abs_diff"] for x in off["checks"]):.2e}`); `{len(rep666)}` seed-666 replay checks exact (max diff `{max(float(r["abs_diff"]) for r in rep666):.2e}`).\n',
        '## 1. Training Summary (All 9 SECONDNet Models)\n',
        '| Seed | Arm | Epochs | Updates | Train Hours | First Epoch Loss | Last Epoch Loss | Empty GT Exposures | Weights SHA-256 (prefix) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---|',
    ]
    for r in sorted(tr_rows, key=lambda x: (int(x['seed']), x['arm'])):
        lines.append(
            f"| {r['seed']} | `{r['arm']}` | {r['epochs']} | {r['updates']} | {float(r['train_hours']):.2f} | "
            f"{float(r['first_epoch_loss']):.4f} | {float(r['last_epoch_loss']):.4f} | {r['empty_gt_exposures']} | `{r['weights_sha256'][:12]}` |"
        )

    lines.extend([
        '\n## 2. SECONDNet 3-Seed Mean ± SD (Full 3,769 KITTI Val Frames)\n',
        '| Condition | Class | S0_plain Raw | S1_dropout Raw | S2_A2 Raw | S2 TempScale_OOF | S2 HardVeto_2D | S2 SoftFusion_2D | Δ(S2 Raw − S1 Raw) | Δ(S2 Soft − S0 Raw) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for cond in CONDITIONS:
        for cls in CLASSES:
            s0 = sec[('S0_plain', cond, 'Raw', cls)]
            s1 = sec[('S1_uniform_dropout', cond, 'Raw', cls)]
            s2 = sec[('S2_A2_nofilter', cond, 'Raw', cls)]
            ts = sec[('S2_A2_nofilter', cond, 'TempScale_OOF', cls)]
            hv = sec[('S2_A2_nofilter', cond, 'HardVeto_2D', cls)]
            sf = sec[('S2_A2_nofilter', cond, 'SoftFusion_2D', cls)]
            d1 = sec_deltas[('S2_Raw_vs_S1_Raw', cond, cls)]
            d0 = sec_deltas[('S2_SoftFusion_vs_S0_Raw', cond, cls)]
            lines.append(
                f"| `{cond}` | {cls} | {fmt(s0['ap_mean'])}±{fmt(s0['ap_sd'])} | {fmt(s1['ap_mean'])}±{fmt(s1['ap_sd'])} | "
                f"{fmt(s2['ap_mean'])}±{fmt(s2['ap_sd'])} | {fmt(ts['ap_mean'])}±{fmt(ts['ap_sd'])} | "
                f"{fmt(hv['ap_mean'])}±{fmt(hv['ap_sd'])} | **{fmt(sf['ap_mean'])}±{fmt(sf['ap_sd'])}** | "
                f"{signed(d1['ap_delta_mean'])} ({d1['ap_pos_seeds']}/3) | {signed(d0['ap_delta_mean'])} ({d0['ap_pos_seeds']}/3) |"
            )

    lines.append('\n## 3. Paper Tables & Figures Automatically Upgraded\n')
    lines.append(f'- Updated `tab1_main_3769.tex`, `tab3_posthoc_ablation.tex`, `tab4_latency_pareto.tex`, and `fig1..fig4.png` in `{PAPER_SCRATCH}` and `{PAPER_MIRROR}`.')
    (OUT / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    sr = [
        '# SECONDNet 3-Seed Status Review\n',
        '- Status: **COMPLETE**',
        '- Newly trained SECONDNet models (`667, 668` × `S0, S1, S2`): **6/6** (all 80 epochs / 74,240 updates)',
        '- Combined 3-seed evaluation models: **9** (3 seeds × 3 arms) × 4 conditions on **3,769** frames',
        '- Paper LaTeX tables & figures upgraded: **Yes** (`tab1`, `tab3`, `tab4`, `fig1..fig4`)',
    ]
    (OUT / 'STATUS_REVIEW.md').write_text('\n'.join(sr) + '\n', encoding='utf-8')
    atomic_json(OUT / 'report_complete.json', dict(complete=True, sources=src, finished_unix=time.time()))
    print('REPORT AND PAPER TABLES UPGRADE COMPLETE', flush=True)


if __name__ == '__main__':
    run()