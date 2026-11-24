"""Keep exported labels tied to verified cell data and retain unresolved rows."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
import surface_calibrated_grid as grid
import report_surface_calibrated_grid as report


def saved_cells(out):
    manifest = dict(distances=list(grid.DISTANCES), noise=list(grid.NOISE),
                    reliability_bits=list(grid.BITS), chunk_size=grid.CHUNK,
                    chunks_per_cell=grid.CHUNKS, shots_per_cell=grid.CHUNK*grid.CHUNKS,
                    final_flip=True, seed_root=grid.A.ROOT_SEED,
                    seed_format='[root, 1, distance, noise_index, chunk]')
    grid.write_json(out / 'manifest.json', manifest)
    names = ['hard', 'cont'] + [f'{f}{b}' for b in grid.BITS for f in grid.A.FAMILIES]
    hashes = {}
    for p in grid.NOISE:
        for d in grid.DISTANCES:
            name = grid.cell_name(d, p) + '.json'
            cell = dict(distance=d, p=p, rounds=d, shots=grid.CHUNK*grid.CHUNKS,
                        final_flip=True, arm_order=names, arms={n: {} for n in names})
            grid.write_json(out / name, cell)
            hashes[name] = grid.file_hash(out / name)
    analysis = dict(sampling_manifest_sha256=grid.file_hash(out / 'manifest.json'), summary_sha256=hashes)
    grid.write_json(out / 'analysis_manifest.json', analysis)
    return analysis


def test_export_rejects_substituted_cell_and_stale_hash(tmp_path):
    analysis = saved_cells(tmp_path)
    assert len(report.load_cells(tmp_path)[1]) == 9
    name = 'surface-d5-p025.json'
    path = tmp_path / name
    cell = json.loads(path.read_text())
    cell['distance'] = 7
    grid.write_json(path, cell)
    with pytest.raises(ValueError, match='hash'):
        report.load_cells(tmp_path)
    analysis['summary_sha256'][name] = grid.file_hash(path)
    grid.write_json(tmp_path / 'analysis_manifest.json', analysis)
    with pytest.raises(ValueError, match='identity'):
        report.load_cells(tmp_path)


def test_export_rejects_missing_arm(tmp_path):
    analysis = saved_cells(tmp_path)
    name = 'surface-d5-p025.json'
    path = tmp_path / name
    cell = json.loads(path.read_text())
    cell['arms'].pop('mi2')
    grid.write_json(path, cell)
    analysis['summary_sha256'][name] = grid.file_hash(path)
    grid.write_json(tmp_path / 'analysis_manifest.json', analysis)
    with pytest.raises(ValueError, match='arms'):
        report.load_cells(tmp_path)


def test_missing_interval_keeps_point_without_errorbar(tmp_path):
    fig, axes = report.plt.subplots(1, 2)
    ax = axes[0]
    report.plot_intervals(ax, [5, 7, 9], [1.02, 1.04, None],
                          [[1.01, 1.03], None, None], color='blue', label='Readout')
    labels = ax.get_legend_handles_labels()[1]
    assert 'Interval unavailable' in labels
    assert ax.lines[0].get_ydata()[1] == 1.04
    legend = report.combined_legend(axes)
    assert 'Interval unavailable' in [t.get_text() for t in legend.get_texts()]
    fig.savefig(tmp_path / 'unresolved.png')
    report.plt.close(fig)
