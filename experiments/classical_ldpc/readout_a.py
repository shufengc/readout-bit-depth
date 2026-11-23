"""Adapter: use member A's readout tables
(feasibility/readout-bit-depth/readout_quantization.py) in the LDPC experiments.

A's arm names count RELIABILITY bits b; stored bits = b + 1 (incl. sign).
D's configs count total stored bits B. So D's B-bit config uses A's arm
with b = B - 1:

    D method      A arm      meaning
    mi_opt        mi{b}      MI-optimal thresholds on |y|, calibrated weights
    uniform_y     us{b}      equal-step thresholds on |y| (step tuned for MI), calibrated
    uniform_p     pc{b}      full uniform grid in flip prob q (2^b levels), calibrated
    legacy_round  ur{b}      legacy q grid (2^(b-1)+1 levels), rounded-q weights
    legacy_calib  uc{b}      same bins as ur{b}, calibrated weights
    released_round pz{b}     same bins as pc{b}, rounded-q weights (zero -> step/4)

Positive LLR supports bit 0 in both codebases, and D's BPSK maps bit 0 to +1.
"""
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "feasibility", "readout-bit-depth"))
import readout_quantization as RQ  # noqa: E402

ARM = {"mi_opt": "mi", "uniform_y": "us", "uniform_p": "pc",
       "legacy_round": "ur", "legacy_calib": "uc", "released_round": "pz"}


class AReadout:
    def __init__(self, ro):
        self.ro = ro
        self.n_bits = ro.stored_bits
        self.pos = np.asarray(ro.thresholds)
        self.weights = np.asarray(ro.weights)

    def quantize(self, y):
        return self.ro.signed_llr(y)

    def mutual_info(self):
        return self.ro.mi


def design_quantizer(sigma, n_bits, method="mi_opt"):
    """Same signature as channel.design_quantizer; n_bits = total stored bits."""
    sigma = float(sigma)
    if n_bits is None or n_bits == np.inf:
        return AReadout(RQ.build_readout(sigma, "cont"))
    if n_bits == 1:
        return AReadout(RQ.build_readout(sigma, "hard"))
    return AReadout(RQ.build_readout(sigma, f"{ARM[method]}{n_bits - 1}"))
