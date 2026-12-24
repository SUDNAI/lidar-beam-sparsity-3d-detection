"""Redraw Figure 3 at native IEEEtran double-column width (0.96\\textwidth = 6.88 in).

Reads authoritative 3-seed Pareto and latency data directly from:
  - camera_pareto_summary_3769.csv (PointPillars)
  - camera_pareto_second_3seed_3769.csv (SECONDNet)
  - latency_summary.json (RTX 3060 batch-1 timings)
and writes:
  figures/fig3_latency_pareto.png (6.88 x 2.18 in, 600 DPI -> 4128 x 1308 px)
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent.parent
RESULTS = PAPER_DIR / 'results' / 'tables'
PP_PARETO_CSV = RESULTS / 'pp_camera_pareto_summary_3769.csv'
SEC_PARETO_CSV = RESULTS / 'second_camera_pareto_3seed.csv'
LAT_JSON = RESULTS / 'latency' / 'latency_summary.json'
OUT_PNG = PAPER_DIR / 'paper' / 'figures' / 'fig3_latency_pareto.png'

VARIANTS_BY_LAT = [
    'frcnn_mv3_320_fp32',
    'frcnn_mv3_800_fp32',
    'frcnn_mv3_800_fp16',
    'ssdlite_mv3_320_fp32',
]
SHORT_LABELS = {
    'frcnn_mv3_320_fp32': 'FRCNN-320',
    'frcnn_mv3_800_fp32': 'FRCNN-800 FP32',
    'frcnn_mv3_800_fp16': 'FRCNN-800 FP16',
    'ssdlite_mv3_320_fp32': 'SSDLite-320',
}
BAR_XLABELS = {
    'frcnn_mv3_320_fp32': 'FRCNN-320\nFP32',
    'frcnn_mv3_800_fp32': 'FRCNN-800\nFP32',
    'frcnn_mv3_800_fp16': 'FRCNN-800\nFP16',
    'ssdlite_mv3_320_fp32': 'SSDLite\n320 FP32',
}

EXPECTED_PP_16 = {
    'frcnn_mv3_320_fp32': 49.19,
    'frcnn_mv3_800_fp32': 51.02,
    'frcnn_mv3_800_fp16': 51.00,
    'ssdlite_mv3_320_fp32': 48.44,
}
EXPECTED_SEC_16 = {
    'frcnn_mv3_320_fp32': 52.33,
    'frcnn_mv3_800_fp32': 54.24,
    'frcnn_mv3_800_fp16': 54.24,
    'ssdlite_mv3_320_fp32': 51.95,
}
EXPECTED_PP_TOT = {
    'frcnn_mv3_320_fp32': 49.8,
    'frcnn_mv3_800_fp32': 54.0,
    'frcnn_mv3_800_fp16': 54.6,
    'ssdlite_mv3_320_fp32': 60.8,
}
EXPECTED_SEC_TOT = {
    'frcnn_mv3_320_fp32': 62.5,
    'frcnn_mv3_800_fp32': 66.6,
    'frcnn_mv3_800_fp16': 67.3,
    'ssdlite_mv3_320_fp32': 73.4,
}


def main() -> None:
    with PP_PARETO_CSV.open('r', encoding='utf-8', newline='') as f:
        pp_map = {
            r['cam_variant']: r
            for r in csv.DictReader(f)
            if r['arch'] == 'pp_A2_3seed'
            and r['condition'] == 'lidar16'
            and r['method'] == 'SoftFusion_2D'
        }
    with SEC_PARETO_CSV.open('r', encoding='utf-8', newline='') as f:
        sec_map = {
            r['cam_variant']: r
            for r in csv.DictReader(f)
            if r['condition'] == 'lidar16'
            and r['method'] == 'SoftFusion_2D'
        }
    with LAT_JSON.open('r', encoding='utf-8') as f:
        lat = json.load(f)

    xs = [float(lat['cam_2d'][v]['total_mean_ms']) for v in VARIANTS_BY_LAT]
    pp_y = [float(pp_map[v]['mean_3cls_ap']) for v in VARIANTS_BY_LAT]
    sec_y = [float(sec_map[v]['mean_3cls_ap_mean']) for v in VARIANTS_BY_LAT]

    for v, py, sy in zip(VARIANTS_BY_LAT, pp_y, sec_y):
        assert abs(py - EXPECTED_PP_16[v]) < 0.01, f'PP mismatch {v}: {py}'
        assert abs(sy - EXPECTED_SEC_16[v]) < 0.01, f'SEC mismatch {v}: {sy}'

    t2d = np.array(xs)
    tpp_val = float(lat['det_3d']['pp_A2_nofilter__full_clean3769']['total_mean_ms'])
    tsec_val = float(lat['det_3d']['second_S2_A2_nofilter__full_clean3769']['total_mean_ms'])
    tfus_val = float(lat['fusion_cpu']['total_mean_ms'])
    tpp = np.full(len(VARIANTS_BY_LAT), tpp_val)
    tsec = np.full(len(VARIANTS_BY_LAT), tsec_val)
    tfus = np.full(len(VARIANTS_BY_LAT), tfus_val)

    for i, v in enumerate(VARIANTS_BY_LAT):
        pp_tot = tpp[i] + t2d[i] + tfus[i]
        sec_tot = tsec[i] + t2d[i] + tfus[i]
        assert abs(pp_tot - EXPECTED_PP_TOT[v]) < 0.1, f'PP tot mismatch {v}: {pp_tot}'
        assert abs(sec_tot - EXPECTED_SEC_TOT[v]) < 0.1, f'SEC tot mismatch {v}: {sec_tot}'

    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 7.2,
        'axes.titlesize': 8.0,
        'axes.labelsize': 7.8,
        'xtick.labelsize': 7.2,
        'ytick.labelsize': 7.2,
        'legend.fontsize': 6.8,
        'mathtext.fontset': 'dejavusans',
        'axes.linewidth': 0.7,
        'xtick.major.width': 0.65,
        'ytick.major.width': 0.65,
        'xtick.major.size': 2.6,
        'ytick.major.size': 2.6,
    })

    # Native 1:1 size with 0.96\textwidth in IEEEtran conference (7.16 in * 0.96 = 6.88 in)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.88, 2.18), dpi=600)
    fig.subplots_adjust(left=0.068, right=0.992, bottom=0.195, top=0.895, wspace=0.19)

    # Panel (a): 2D Latency vs. 16-Beam Mean AP
    ax1.plot(
        xs, pp_y, '-', color='#1f77b4', linewidth=1.5,
        marker='o', markersize=5.2, markeredgecolor='#1a1a1a', markeredgewidth=0.6,
        label='PP A2 (3-seed) + SF', zorder=4,
    )
    ax1.plot(
        xs, sec_y, '-', color='#d95f02', linewidth=1.5,
        marker='s', markersize=5.0, markeredgecolor='#1a1a1a', markeredgewidth=0.6,
        label='SECOND S2 (3-seed) + SF', zorder=4,
    )

    leader = dict(arrowstyle='-', color='#666666', lw=0.6, shrinkA=1.5, shrinkB=4.0)
    sec_offsets = {
        'frcnn_mv3_320_fp32': ((-2, 16), 'left', 'bottom'),
        'frcnn_mv3_800_fp32': ((-16, 9), 'right', 'bottom'),
        'frcnn_mv3_800_fp16': ((8, -18), 'center', 'top'),
        'ssdlite_mv3_320_fp32': ((4, 11), 'right', 'bottom'),
    }
    pp_offsets = {
        'frcnn_mv3_320_fp32': ((8, -11), 'left', 'top'),
        'frcnn_mv3_800_fp32': ((-2, -18), 'center', 'top'),
        'frcnn_mv3_800_fp16': ((14, -2), 'left', 'bottom'),
        'ssdlite_mv3_320_fp32': ((-10, -8), 'right', 'top'),
    }
    for i, v in enumerate(VARIANTS_BY_LAT):
        lbl = SHORT_LABELS[v]
        off_s, ha_s, va_s = sec_offsets[v]
        ax1.annotate(
            lbl, (xs[i], sec_y[i]),
            textcoords='offset points', xytext=off_s,
            ha=ha_s, va=va_s, fontsize=7.0, color='#8c3b00',
            arrowprops=leader, zorder=5,
        )
        off_p, ha_p, va_p = pp_offsets[v]
        ax1.annotate(
            lbl, (xs[i], pp_y[i]),
            textcoords='offset points', xytext=off_p,
            ha=ha_p, va=va_p, fontsize=7.0, color='#124e78',
            arrowprops=leader, zorder=5,
        )

    ax1.set_title('(a) 2D Latency vs. 16-Beam Mean AP (3,769 Frames)', fontweight='bold', pad=5.0)
    ax1.set_xlabel('2D Detector Mean Latency (ms/frame, RTX 3060)', labelpad=3.0)
    ax1.set_ylabel(r'16-Beam 3-Class Mean $\mathrm{AP}_{R40}$ (%)', labelpad=3.0)
    ax1.set_xlim(19.0, 33.1)
    ax1.set_ylim(47.1, 56.0)
    ax1.set_xticks([20, 22, 24, 26, 28, 30, 32])
    ax1.set_yticks([48, 49, 50, 51, 52, 53, 54, 55])
    ax1.tick_params(axis='both', pad=2.5)
    ax1.grid(True, linestyle='--', alpha=0.35, linewidth=0.6, zorder=0)
    ax1.legend(
        loc='upper right', frameon=True, framealpha=0.92,
        edgecolor='#cccccc', handlelength=1.6, borderpad=0.30,
        labelspacing=0.22, handletextpad=0.45, fontsize=6.8,
    )

    # Panel (b): Clean-64 Sequential Latency Breakdown
    bars_x = np.arange(len(VARIANTS_BY_LAT))
    w = 0.35
    bar_kw = dict(edgecolor='#222222', linewidth=0.5, zorder=3)
    ax2.bar(bars_x - w / 2, tpp, w, color='#4e79a7', label='PP 3D (Clean)', **bar_kw)
    ax2.bar(bars_x - w / 2, t2d, w, bottom=tpp, color='#f28e2b', label='2D Branch', **bar_kw)
    ax2.bar(bars_x - w / 2, tfus, w, bottom=tpp + t2d, color='#2ca02c', label='CPU Proj.+Assoc.', **bar_kw)

    ax2.bar(bars_x + w / 2, tsec, w, color='#9467bd', label='SECOND 3D (Clean)', **bar_kw)
    ax2.bar(bars_x + w / 2, t2d, w, bottom=tsec, color='#f28e2b', **bar_kw)
    ax2.bar(bars_x + w / 2, tfus, w, bottom=tsec + t2d, color='#2ca02c', **bar_kw)

    bar_lbl_bbox = dict(boxstyle='square,pad=0.06', facecolor='white', edgecolor='none', alpha=0.88)
    for i in range(len(VARIANTS_BY_LAT)):
        pt = tpp[i] + t2d[i] + tfus[i]
        st = tsec[i] + t2d[i] + tfus[i]
        ax2.text(bars_x[i] - w / 2, pt + 1.4, f'{pt:.1f}', ha='center', va='bottom', fontsize=6.7, color='#1a1a1a', bbox=bar_lbl_bbox, zorder=6)
        ax2.text(bars_x[i] + w / 2, st + 1.4, f'{st:.1f}', ha='center', va='bottom', fontsize=6.7, color='#1a1a1a', bbox=bar_lbl_bbox, zorder=6)

    ax2.axhline(66.67, color='#b22222', linestyle='--', linewidth=0.95, zorder=2)
    ax2.axhline(50.00, color='#16a085', linestyle=':', linewidth=1.05, zorder=2)
    ax2.text(3.48, 66.67, '15 FPS\n(66.7 ms)', ha='left', va='center', fontsize=6.6, color='#8f1d1d', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor='none', alpha=0.88), zorder=6)
    ax2.text(3.48, 50.00, '20 FPS\n(50.0 ms)', ha='left', va='center', fontsize=6.6, color='#0f715e', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor='none', alpha=0.88), zorder=6)

    ax2.set_title('(b) Clean-64 Sequential Latency Breakdown', fontweight='bold', pad=5.0)
    ax2.set_ylabel('Latency (ms/frame)', labelpad=3.0)
    ax2.set_xticks(bars_x)
    ax2.set_xticklabels([BAR_XLABELS[v] for v in VARIANTS_BY_LAT], fontsize=6.8)
    ax2.set_xlim(-0.55, 4.58)
    ax2.set_ylim(0, 96)
    ax2.set_yticks([0, 20, 40, 60, 80])
    ax2.tick_params(axis='both', pad=2.5)
    ax2.grid(axis='y', linestyle='--', alpha=0.35, linewidth=0.6, zorder=0)
    ax2.legend(
        loc='upper left', ncol=2, frameon=True, framealpha=0.92,
        edgecolor='#cccccc', handlelength=1.2, borderpad=0.30,
        labelspacing=0.22, columnspacing=0.9, handletextpad=0.40, fontsize=6.6,
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    # Save WITHOUT bbox_inches='tight' so physical width is strictly 6.88 in (1:1 scale)
    fig.savefig(OUT_PNG, dpi=600)
    plt.close(fig)
    print(f'Saved: {OUT_PNG}')
    for i, v in enumerate(VARIANTS_BY_LAT):
        print(f'  {v:22s}: 2D={xs[i]:.2f}, PP_16b={pp_y[i]:.2f}, SEC_16b={sec_y[i]:.2f}, PP_tot={tpp[i]+t2d[i]+tfus[i]:.1f}, SEC_tot={tsec[i]+t2d[i]+tfus[i]:.1f}')


if __name__ == '__main__':
    main()
