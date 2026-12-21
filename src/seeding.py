"""
Reproducibility settings: a global seed offset for repeated-seed experiments
and a pinned XGBoost thread count (see XGB_N_JOBS).

Every model keeps its own fixed base seed (42 for XGBoost, the NumPy MLPs,
TabNet and FT-Transformer; 0 for the MLP mini-batch shuffling). offset_seed()
adds a process-wide offset to that base at call time, so offset 0 (the
default) reproduces the original single-seed results exactly, and
set_seed_offset(k) reruns every model with a different but still fixed seed.
"""

_SEED_OFFSET = 0


def set_seed_offset(offset):
    global _SEED_OFFSET
    _SEED_OFFSET = int(offset)


def offset_seed(base):
    return int(base) + _SEED_OFFSET


# XGBoost's "hist" trees depend on the thread count (split-finding sums are
# accumulated per thread), e.g. KET article RMSLE 0.538 / 0.525 / 0.519 / 0.543
# with 1 / 2 / 4 / 8 threads. Pinning it makes XGBoost results reproducible on
# any machine with at least this many cores; 4 matches the saved horizon results.
XGB_N_JOBS = 4
