"""Rebuild comparison tables and figures from the completed surface grid."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'results/2026-11-23-surface-calibrated')
    args = parser.parse_args()
    out = args.out
    manifest = json.loads((out / 'manifest.json').read_text())
    cells, arm_rows, contrasts = [], [], []
    for p in manifest['noise']:
        for d in manifest['distances']:
            cell = json.loads((out / f'surface-d{d}-p{round(p*1000):03d}.json').read_text())
            if cell['shots'] != manifest['shots_per_cell'] or not cell['final_flip']:
                raise ValueError('Summary differs from the declared experiment')
            cells.append(cell)
            for name, arm in cell['arms'].items():
                interval = arm['ratio_to_cont_95'] or [None, None]
                arm_rows.append(dict(p=p, d=d, shots=cell['shots'], arm=name,
                                     stored_bits=arm['stored_bits'], levels=arm['levels'],
                                     failures=arm['failures'], logical_error_rate=arm['logical_error_rate'],
                                     ratio_to_cont=arm['ratio_to_cont'], ratio_lower_95=interval[0],
                                     ratio_upper_95=interval[1], classification_1p05=arm['classification_1p05']))
            for bits, pairs in cell['contrasts'].items():
                for name, pair in pairs.items():
                    interval = pair['normal_95'] or [None, None]
                    contrasts.append(dict(p=p, d=d, reliability_bits=int(bits), contrast=name,
                                          left=pair['left'], right=pair['right'], difference=pair['difference'],
                                          standard_error=pair['standard_error'], lower_95=interval[0], upper_95=interval[1],
                                          left_only_fails=pair['left_only_fails'], right_only_fails=pair['right_only_fails']))
    write_csv(out / 'arms.csv', arm_rows)
    write_csv(out / 'contrasts.csv', contrasts)
    counts = {}
    for family in ('us', 'mi'):
        for b in manifest['reliability_bits']:
            name = f'{family}{b}'
            counts[name] = {state: sum(c['arms'][name]['classification_1p05'] == state for c in cells)
                            for state in ('within', 'beyond', 'unresolved')}
    (out / 'summary.json').write_text(json.dumps({'cells': len(cells), 'shots_per_cell': manifest['shots_per_cell'],
                                                 'classification_counts': counts}, indent=2) + '\n')
    figdir = out / 'figures'
    figdir.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                         'legend.frameon': False, 'savefig.dpi': 180})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True, constrained_layout=True)
    styles = [('us2', '#2166ac', 'o', '-', -.09, 'Uniform, 2 reliability bits'),
              ('mi2', '#2166ac', 's', '--', -.03, 'MI-optimal, 2 reliability bits'),
              ('us3', '#b35806', 'o', '-', .03, 'Uniform, 3 reliability bits'),
              ('mi3', '#b35806', 's', '--', .09, 'MI-optimal, 3 reliability bits')]
    for ax, p in zip(axes, manifest['noise']):
        selected = [c for c in cells if c['p'] == p]
        for arm, color, marker, line, offset, label in styles:
            ds = np.array([c['distance'] for c in selected])
            ratio = np.array([c['arms'][arm]['ratio_to_cont'] for c in selected])
            ci = np.array([c['arms'][arm]['ratio_to_cont_95'] for c in selected])
            ax.errorbar(ds+offset, ratio, yerr=[ratio-ci[:,0], ci[:,1]-ratio],
                        color=color, marker=marker, linestyle=line, capsize=3, label=label)
        ax.axhline(1.05, color='#333333', linestyle=':', label='5 percent target')
        ax.axhline(1, color='#aaaaaa', linewidth=.8)
        ax.set_title(f'Data-flip probability p = {p:.3f}')
        ax.set_xticks(manifest['distances'])
        ax.set_xlabel('Code distance d')
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Logical error rate / continuous readout')
    axes[-1].legend(fontsize=8, loc='upper left')
    fig.suptitle('Readout precision across distance, paired 95 percent intervals')
    fig.savefig(figdir / 'readout-target.png')
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True, constrained_layout=True)
    for ax, p in zip(axes, manifest['noise']):
        for label, key, color, offset in [('Legacy bins', 'legacy_calibration', '#2166ac', -.06),
                                         ('Full grid', 'released_grid_calibration', '#b35806', .06)]:
            selected = [r for r in contrasts if r['p'] == p and r['reliability_bits'] == 2 and r['contrast'] == key]
            y = np.array([r['difference'] for r in selected])*100
            lo = np.array([r['lower_95'] for r in selected])*100
            hi = np.array([r['upper_95'] for r in selected])*100
            ax.errorbar(np.array([r['d'] for r in selected])+offset,y,yerr=[y-lo,hi-y],fmt='o-',
                        color=color,label=label,capsize=3)
        ax.set_title(f'Data-flip probability p = {p:.3f}')
        ax.set_xlabel('Code distance d')
        ax.set_xticks(manifest['distances'])
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Reduction in logical error, percentage points')
    axes[-1].legend()
    fig.suptitle('Calibration changes weights while keeping each partition fixed')
    fig.savefig(figdir / 'calibration.png')
    plt.close(fig)
    print(json.dumps(counts, indent=2))


if __name__ == '__main__':
    main()
