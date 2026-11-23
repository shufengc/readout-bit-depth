"""Reject substituted chunks and environment changes on resume."""

from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
from surface_grid_validation import validate_chunk, validate_environment
import surface_calibrated_grid as grid


def example():
    expected = dict(d=7, p=.03, chunk=2, arm_order=['cont', 'mi2'], seed=[11, 1, 7, 1, 2], shots=10)
    part = dict(distance=7, p=.03, chunk=2, arm_order=expected['arm_order'], seed=expected['seed'],
                paired_tally=dict(n=10, k=[2, 3], x=[[0, 1], [1, 0]]))
    return part, expected


def test_cell_seed_and_arm_substitution_are_rejected():
    part, expected = example()
    validate_chunk(part, **expected)
    for name, wrong in [('distance', 5), ('p', .025), ('chunk', 0),
                        ('arm_order', ['mi2', 'cont']), ('seed', [11, 1, 7, 1, 3])]:
        changed = deepcopy(part)
        changed[name] = wrong
        with pytest.raises(ValueError):
            validate_chunk(changed, **expected)


def test_invalid_counts_are_rejected():
    part, expected = example()
    for tally in [dict(n=9, k=[2, 3], x=[[0, 1], [1, 0]]),
                  dict(n=10, k=[2, 3], x=[[0, 2], [2, 0]]),
                  dict(n=10, k=[2, 3], x=[[0, 1], [0, 0]])]:
        changed = deepcopy(part)
        changed['paired_tally'] = tally
        with pytest.raises(ValueError):
            validate_chunk(changed, **expected)


def test_resume_environment_must_match():
    manifest = {'versions': {'numpy': '2.5.4'}}
    validate_environment(manifest, {'numpy': '2.5.4'})
    with pytest.raises(ValueError):
        validate_environment(manifest, {'numpy': '2.5.3'})


def test_summarize_rejects_wrong_cell_before_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(grid, 'CHUNKS', 1)
    arms = grid.readouts(.025)
    path = tmp_path / 'chunks' / 'surface-d5-p025' / '000.json'
    path.parent.mkdir(parents=True)
    part = dict(distance=7, p=.025, chunk=0,
                seed=[grid.A.ROOT_SEED, 1, 5, 0, 0],
                arm_order=[a.name for a in arms],
                paired_tally=dict(n=grid.CHUNK, k=[10]*len(arms),
                                  x=[[0]*len(arms) for _ in arms]))
    path.write_text(json.dumps(part))
    with pytest.raises(ValueError, match='distance'):
        grid.summarize(tmp_path, 5, .025, arms)
    assert not (tmp_path / 'surface-d5-p025.json').exists()
    part['distance'] = 5
    path.write_text(json.dumps(part))
    grid.summarize(tmp_path, 5, .025, arms)
    result = json.loads((tmp_path / 'surface-d5-p025.json').read_text())
    assert result['arms']['cont']['ratio_to_cont_95'] == [1, 1]
    assert result['arms']['mi2']['ratio_to_cont_95'] is None
    assert result['arms']['mi2']['classification_1p05'] == 'unresolved'


def test_protocol_budget_and_round_changes_are_rejected():
    manifest = dict(distances=list(grid.DISTANCES), noise=list(grid.NOISE),
                    reliability_bits=list(grid.BITS), chunk_size=grid.CHUNK,
                    chunks_per_cell=grid.CHUNKS, shots_per_cell=grid.CHUNK*grid.CHUNKS,
                    final_flip=True, seed_root=grid.A.ROOT_SEED,
                    seed_format='[root, 1, distance, noise_index, chunk]')
    grid.validate_protocol(manifest)
    for name, value in [('final_flip', False), ('shots_per_cell', 120000)]:
        changed = {**manifest, name: value}
        with pytest.raises(ValueError, match=name):
            grid.validate_protocol(changed)
