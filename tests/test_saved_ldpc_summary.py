"""A saved-data rebuild must never silently launch missing simulations."""

from pathlib import Path
import subprocess
import sys


def test_analyze_only_rejects_missing_inputs_without_generating_counts(tmp_path):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, str(root/'experiments/ldpc_bit_depth.py'),
                             '--backend', 'A', '--analyze-only', '--out', str(tmp_path)],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 2
    assert 'Missing saved inputs' in result.stderr
    assert not list(tmp_path.rglob('*.csv'))
