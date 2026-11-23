"""Reject substituted chunks and environment changes on resume."""

from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
from surface_grid_validation import validate_chunk, validate_environment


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
