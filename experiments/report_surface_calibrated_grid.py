"""Rebuild comparison tables and figures from the completed surface grid."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from surface_calibrated_grid import A, BITS, file_hash, validate_protocol

ROOT = Path(__file__).resolve().parents[1]


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_cells(out):
    manifest = json.loads((out / 'manifest.json').read_text())
    validate_protocol(manifest)
    analysis = json.loads((out / 'analysis_manifest.json').read_text())
    if analysis['sampling_manifest_sha256'] != file_hash(out / 'manifest.json'):
        raise ValueError('Sampling manifest changed after analysis')
    expected = ['hard', 'cont'] + [f'{family}{b}' for b in BITS for family in A.FAMILIES]
    cells = []
    for p in manifest['noise']:
        for d in manifest['distances']:
            name = f'surface-d{d}-p{round(p*1000):03d}.json'
            path = out / name
            if analysis['summary_sha256'].get(name) != file_hash(path):
                raise ValueError(f'Summary hash differs from the analysis record: {name}')
            cell = json.loads(path.read_text())
            if cell['distance'] != d or cell['p'] != p or cell['rounds'] != d:
                raise ValueError(f'Summary cell identity differs from its filename: {name}')
            if cell['shots'] != manifest['shots_per_cell'] or cell['final_flip'] is not True:
                raise ValueError('Summary differs from the declared experiment')
            if cell['arm_order'] != expected or set(cell['arms']) != set(expected):
                raise ValueError('Summary arms differ from the declared experiment')
            cells.append(cell)
    return manifest, cells


def plot_intervals(ax, x, y, intervals, *, color, marker='o', linestyle='-', label):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ci = np.asarray([v if v is not None else [np.nan, np.nan] for v in intervals], float)
    valid = np.isfinite(y) & np.all(np.isfinite(ci), axis=1)
    ax.plot(x, y, color=color, marker=marker, linestyle=linestyle, label=label)
    if valid.any():
        ax.errorbar(x[valid], y[valid], yerr=[y[valid]-ci[valid, 0], ci[valid, 1]-y[valid]],
                    color=color, fmt='none', capsize=3)
    missing = np.isfinite(y) & ~valid
    if missing.any():
        ax.scatter(x[missing], y[missing], color=color, marker='x', s=70, zorder=5,
                   label='Interval unavailable')


def combined_legend(axes, **kwargs):
    entries = {}
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            entries.setdefault(label, handle)
    return axes[-1].legend(entries.values(), entries.keys(), **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'results/2026-11-23-surface-calibrated')
    args = parser.parse_args()
    out = args.out
    manifest, cells = load_cells(out)
    arm_rows, contrasts = [], []
    for cell in cells:
        p, d = cell['p'], cell['distance']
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
    styles = [('us2', '#2166ac', 'o', '-', -.09, 'Uniform magnitude, 2 reliability bits'),
              ('mi2', '#2166ac', 's', '--', -.03, 'MI-optimal, 2 reliability bits'),
              ('us3', '#b35806', 'o', '-', .03, 'Uniform magnitude, 3 reliability bits'),
              ('mi3', '#b35806', 's', '--', .09, 'MI-optimal, 3 reliability bits')]
    for ax, p in zip(axes, manifest['noise']):
        selected = [c for c in cells if c['p'] == p]
        for arm, color, marker, line, offset, label in styles:
            ds = np.array([c['distance'] for c in selected])
            ratio = np.array([c['arms'][arm]['ratio_to_cont'] for c in selected])
            ci = [c['arms'][arm]['ratio_to_cont_95'] for c in selected]
            plot_intervals(ax, ds+offset, ratio, ci,
                           color=color, marker=marker, linestyle=line, label=label)
        ax.axhline(1.05, color='#333333', linestyle=':', label='5 percent target')
        ax.axhline(1, color='#aaaaaa', linewidth=.8)
        ax.set_title(f'Data-flip probability p = {p:.3f}')
        ax.set_xticks(manifest['distances'])
        ax.set_xlabel('Code distance d')
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Logical error rate / continuous readout')
    combined_legend(axes, fontsize=8, loc='upper left')
    fig.suptitle('Readout precision across distance, paired 95 percent intervals')
    fig.savefig(figdir / 'readout-target.png')
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True, constrained_layout=True)
    for ax, p in zip(axes, manifest['noise']):
        for label, key, color, offset in [('Legacy bins', 'legacy_calibration', '#2166ac', -.06),
                                         ('Full grid', 'released_grid_calibration', '#b35806', .06)]:
            selected = [r for r in contrasts if r['p'] == p and r['reliability_bits'] == 2 and r['contrast'] == key]
            y = np.array([r['difference'] for r in selected])*100
            ci = [[r['lower_95']*100, r['upper_95']*100] if r['lower_95'] is not None else None
                  for r in selected]
            plot_intervals(ax, np.array([r['d'] for r in selected])+offset, y, ci,
                           color=color, label=label)
        ax.set_title(f'Data-flip probability p = {p:.3f}')
        ax.set_xlabel('Code distance d')
        ax.set_xticks(manifest['distances'])
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Reduction in logical error, percentage points')
    combined_legend(axes)
    fig.suptitle('Calibration with fixed bins, two reliability bits')
    fig.savefig(figdir / 'calibration.png')
    plt.close(fig)
    products = [out / n for n in ('arms.csv', 'contrasts.csv', 'summary.json')]
    products += sorted(figdir.glob('*.png'))
    report_record = {'analysis_manifest_sha256': file_hash(out / 'analysis_manifest.json'),
                     'report_source_sha256': file_hash(Path(__file__)),
                     'matplotlib_version': matplotlib.__version__,
                     'output_sha256': {str(p.relative_to(out)): file_hash(p) for p in products}}
    (out / 'report_manifest.json').write_text(json.dumps(report_record, indent=2) + '\n')
    print(json.dumps(counts, indent=2))


if __name__ == '__main__':
    main()
