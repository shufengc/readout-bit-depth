"""Validate a saved chunk before using it in a surface-grid summary."""

import numpy as np


def validate_chunk(part, *, d, p, chunk, arm_order, seed, shots):
    expected = {'distance': d, 'p': p, 'chunk': chunk, 'arm_order': arm_order, 'seed': seed}
    for name, value in expected.items():
        if part.get(name) != value:
            raise ValueError(f'Chunk {chunk} has an incorrect {name}')
    tally = part['paired_tally']
    if tally['n'] != shots:
        raise ValueError('Chunk sample count differs from its declared budget')
    k, x = np.asarray(tally['k']), np.asarray(tally['x'])
    size = len(arm_order)
    if k.shape != (size,) or x.shape != (size, size):
        raise ValueError('Tally shape differs from the arm list')
    if not np.all(k == np.floor(k)) or not np.all(x == np.floor(x)):
        raise ValueError('Failure counts must be integers')
    if np.any(k < 0) or np.any(k > shots) or np.any(x < 0) or np.any(x > shots):
        raise ValueError('Failure counts are outside the chunk')
    if not np.array_equal(x, x.T) or np.any(np.diag(x)):
        raise ValueError('Discordance matrix is not symmetric with a zero diagonal')
    both_twice = k[:, None] + k[None, :] - x
    if np.any(both_twice % 2) or np.any(both_twice < 0):
        raise ValueError('Discordance does not define joint binary outcomes')
    both = both_twice // 2
    if np.any(both > np.minimum(k[:, None], k[None, :])):
        raise ValueError('Joint failures exceed a marginal count')
    if np.any(k[:, None] + k[None, :] - both > shots):
        raise ValueError('Union of failures exceeds the sample budget')


def validate_environment(manifest, installed):
    if manifest['versions'] != installed:
        raise ValueError('Installed package versions differ from the declared run environment')
