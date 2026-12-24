"""Redraw Figure 4 at native IEEEtran single-column width (0.96\\columnwidth = 3.36 in).

Reads authoritative 3-seed mean metrics directly from the Step 5 (PointPillars)
and SECONDNet 3-seed evaluation CSVs and writes:
  figures/fig4_clean_cyclist_recovery.png (3.36 x 2.48 in, 600 DPI -> 2016 x 1488 px)
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent.parent
RESULTS = PAPER_DIR / 'results' / 'tables'
PP_CSV = RESULTS / 'pp_summary_3seed_3769.csv'
SEC_CSV = RESULTS / 'second_summary_3seed_3769.csv'
OUT_PNG = PAPER_DIR / 'paper' / 'figures' / 'fig4_clean_cyclist_recovery.png'

CLASSES = ['Car', 'Pedestrian', 'Cyclist']

EXPECTED_COORDS = {
    ('pp', 'plain', 'Raw'): (64.2708, 30.2216),
    ('pp', 'uniform_dropout', 'Raw'): (64.3258, 43.8616),
    ('pp', 'A2_nofilter', 'Raw'): (62.1039, 49.1763),
    ('pp', 'A2_nofilter', 'SoftFusion_2D'): (61.4426, 51.0159),
    ('second', 'S0_plain', 'Raw'): (66.1460, 34.5265),
    ('second', 'S1_uniform_dropout', 'Raw'): (65.1667, 40.3656),
    ('second', 'S2_A2_nofilter', 'Raw'): (67.7714, 52.6731),
    ('second', 'S2_A2_nofilter', 'SoftFusion_2D'): (68.4539, 54.2450),
}


def load_table(path: Path) -> dict:
    with path.open('r', encoding='utf-8', newline='') as f:
        return {
            (r['arm'], r['condition'], r['method'], r['class_name']): r
            for r in csv.DictReader(f)
        }


def main() -> None:
    pp = load_table(PP_CSV)
    sec = load_table(SEC_CSV)

    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 7.5,
        'axes.labelsize': 8.0,
        'xtick.labelsize': 7.5,
        'ytick.labelsize': 7.5,
        'legend.fontsize': 7.0,
        'mathtext.fontset': 'dejavusans',
        'axes.linewidth': 0.7,
        'xtick.major.width': 0.65,
        'ytick.major.width': 0.65,
        'xtick.major.size': 2.8,
        'ytick.major.size': 2.8,
    })

    # Native 1:1 size with 0.96\columnwidth in IEEEtran conference (3.50 in * 0.96 = 3.36 in)
    fig, ax = plt.subplots(figsize=(3.36, 2.48), dpi=600)
    fig.subplots_adjust(left=0.145, right=0.98, bottom=0.165, top=0.975)

    # (arch, arm, method, marker, color, label, (dx, dy), ha, va)
    points = [
        ('pp', 'plain', 'Raw', 'o', '#4d4d4d', 'PP Plain', (-6, 0), 'right', 'center'),
        ('pp', 'uniform_dropout', 'Raw', 'o', '#e67e22', 'PP Dropout', (6, 0), 'left', 'center'),
        ('pp', 'A2_nofilter', 'Raw', 'o', '#2980b9', 'PP A2', (5, -4), 'left', 'top'),
        ('pp', 'A2_nofilter', 'SoftFusion_2D', 'o', '#16a085', 'PP A2 + SF', (5, 4), 'left', 'bottom'),
        ('second', 'S0_plain', 'Raw', 's', '#4d4d4d', 'SECOND S0', (6, 2), 'left', 'bottom'),
        ('second', 'S1_uniform_dropout', 'Raw', 's', '#e67e22', 'SECOND S1', (6, 0), 'left', 'center'),
        ('second', 'S2_A2_nofilter', 'Raw', 's', '#2980b9', 'SECOND S2', (-6, -3), 'right', 'top'),
        ('second', 'S2_A2_nofilter', 'SoftFusion_2D', 's', '#16a085', 'SECOND S2 + SF', (-7, 1), 'right', 'center'),
    ]

    coords = {}
    for arch, arm, method, marker, color, label, (dx, dy), ha, va in points:
        tbl = pp if arch == 'pp' else sec
        xc = float(tbl[(arm, 'full_clean3769', method, 'Cyclist')]['ap_mean'])
        y16 = float(np.mean([
            float(tbl[(arm, 'lidar16', method, cls)]['ap_mean']) for cls in CLASSES
        ]))
        exp_x, exp_y = EXPECTED_COORDS[(arch, arm, method)]
        assert abs(xc - exp_x) < 1e-3 and abs(y16 - exp_y) < 1e-3, (
            f'Coordinate mismatch for {(arch, arm, method)}: got ({xc:.4f}, {y16:.4f}), '
            f'expected ({exp_x:.4f}, {exp_y:.4f})'
        )
        coords[(arch, arm, method)] = (xc, y16)
        print(f'{label:16s}: x={xc:.4f}, y={y16:.4f}')

        ax.scatter(
            [xc], [y16],
            marker=marker, s=42, color=color,
            edgecolor='black', linewidth=0.6, zorder=4,
        )
        ax.annotate(
            label, (xc, y16),
            textcoords='offset points', xytext=(dx, dy),
            fontsize=7.3, ha=ha, va=va, color='#1a1a1a', zorder=5,
        )

    # Shift arrows (Raw -> SoftFusion)
    arrow_kw = dict(
        arrowstyle='->', color='#16a085', lw=1.3, ls='--',
        mutation_scale=8.5, shrinkA=4.8, shrinkB=4.8, zorder=3,
    )
    ax.annotate(
        '',
        xy=coords[('pp', 'A2_nofilter', 'SoftFusion_2D')],
        xytext=coords[('pp', 'A2_nofilter', 'Raw')],
        arrowprops=arrow_kw,
    )
    ax.annotate(
        '',
        xy=coords[('second', 'S2_A2_nofilter', 'SoftFusion_2D')],
        xytext=coords[('second', 'S2_A2_nofilter', 'Raw')],
        arrowprops=arrow_kw,
    )

    ax.set_xlim(60.6, 69.5)
    ax.set_ylim(25.8, 56.6)
    ax.set_xticks([62, 64, 66, 68])
    ax.set_yticks([30, 35, 40, 45, 50, 55])

    ax.set_xlabel(r'Clean-64 Cyclist Moderate 3D $\mathrm{AP}_{R40}$ (%)', labelpad=3.0)
    ax.set_ylabel(r'16-Beam 3-Class Mean $\mathrm{AP}_{R40}$ (%)', labelpad=3.0)
    ax.tick_params(axis='both', pad=2.5)
    ax.grid(True, linestyle='--', alpha=0.35, linewidth=0.6, zorder=0)

    legend_handles = [
        Line2D(
            [0], [0], marker='o', color='none', markerfacecolor='#555555',
            markeredgecolor='black', markeredgewidth=0.6, markersize=5.2,
            label='PointPillars (circle)',
        ),
        Line2D(
            [0], [0], marker='s', color='none', markerfacecolor='#555555',
            markeredgecolor='black', markeredgewidth=0.6, markersize=5.0,
            label='SECONDNet (square)',
        ),
        Line2D(
            [0], [0], color='#16a085', linestyle='--', linewidth=1.3,
            label='Raw \u2192 SoftFusion (SF)',
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc='lower right',
        frameon=True,
        framealpha=0.92,
        edgecolor='#cccccc',
        handlelength=1.6,
        borderpad=0.30,
        borderaxespad=0.35,
        labelspacing=0.20,
        handletextpad=0.45,
        fontsize=6.9,
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    # Save WITHOUT bbox_inches='tight' so physical width is strictly 3.36 in (1:1 scale)
    fig.savefig(OUT_PNG, dpi=600)
    plt.close(fig)
    print(f'Saved: {OUT_PNG}')


if __name__ == '__main__':
    main()
