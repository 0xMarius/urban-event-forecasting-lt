"""Which of the optional models can run here, checked before any training starts.

The original five models are always available. CatBoost, TabM, MLP-PLR, TabPFN and TabPFN-3.5
need the `extra-models` packages; the TabPFN methods additionally need their gated weights
(TabPFN-2.5 / TabPFN-3.5) already cached (loading without them opens an interactive browser
login) and a CUDA GPU (on CPU tabpfn refuses larger contexts). Nothing here downloads or logs in.
"""
import importlib.util

OPTIONAL_PACKAGES = {
    "CatBoost": ["catboost"],
    "TabM": ["tabm", "rtdl_num_embeddings"],
    "MLP-PLR": ["tabm", "rtdl_num_embeddings"],
    "TabPFN": ["tabpfn"],
    "TabPFN-3.5": ["tabpfn"],
    "TabPFN-4": [],  # hosted API: the client runs in its own uv environment
}
TABPFN_VERSIONS = {"TabPFN": "v2.5", "TabPFN-3.5": "v3.5"}


def missing_reason(name):
    """None when `name` can run, else a short description of what is missing."""
    packages = OPTIONAL_PACKAGES.get(name)
    if packages is None:
        return None
    absent = [p for p in packages if importlib.util.find_spec(p) is None]
    if absent:
        return f"package(s) not installed: {', '.join(absent)} (install the extra-models extra)"
    if name == "TabPFN-4":
        import shutil
        if __package__:
            from .tabpfn_model import api_token_cached
        else:
            from tabpfn_model import api_token_cached
        if shutil.which("uv") is None:
            return "uv is not on PATH (needed to run the TabPFN-4 API client in its own environment)"
        if not api_token_cached():
            return "no Prior Labs API key (set TABPFN_TOKEN or run the TabPFN setup once)"
        return None
    if name in TABPFN_VERSIONS:
        import torch
        if __package__:
            from .tabpfn_model import weights_cached
        else:
            from tabpfn_model import weights_cached
        version = TABPFN_VERSIONS[name]
        if not weights_cached(version):
            return (f"TabPFN-{version[1:]} weights are not cached "
                    "(gated: accept the licence and authenticate once)")
        if not torch.cuda.is_available():
            return "no CUDA GPU (tabpfn refuses larger contexts on CPU)"
    return None


def select_models(requested, all_names):
    """Models to train, checked before any training.

    requested None = a default run: unavailable optional models are skipped with one warning
    line each, and None is returned when nothing was skipped (all models run). An explicit
    list stops with SystemExit naming what is missing when any requested model is unavailable.
    """
    if requested is not None:
        problems = [f"{name}: {reason}" for name in requested if (reason := missing_reason(name))]
        if problems:
            raise SystemExit("Requested models are unavailable:\n  " + "\n  ".join(problems))
        return list(requested)
    skipped = {name: reason for name in all_names if (reason := missing_reason(name))}
    for name, reason in skipped.items():
        print(f"WARNING: skipping {name}: {reason}", flush=True)
    return [n for n in all_names if n not in skipped] if skipped else None
