"""Save / load probe results in ``<run>/eval/`` (npz arrays + json metadata).

File layout (compatible with the first FULL_TRAIN analysis):
    <stem>.npz   keys "<ckpt>|<param>|grad|per_batch|value"
    <stem>.json  {ckpt: meta (incl. "epoch")}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import numpy as np

from .probe import StructGradResult

_FIELDS = (("grad", "grads"), ("per_batch", "per_batch"), ("value", "values"))


def save_results(stem: Path, results: Mapping[str, StructGradResult]) -> None:
    """Write ``results`` (ckpt -> StructGradResult) to ``stem``.npz / .json."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    arrs = {}
    for k, r in results.items():
        for f, attr in _FIELDS:
            for n, v in getattr(r, attr).items():
                arrs[f"{k}|{n}|{f}"] = v
    np.savez_compressed(stem.with_suffix(".npz"), **arrs)
    meta = {k: r.meta for k, r in results.items()}
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str))


def load_results(stem: Path, epochs: Optional[Mapping[str, int]] = None
                 ) -> Optional[Dict[str, StructGradResult]]:
    """Load cached results; None if missing or the cached epochs differ from
    ``epochs`` (ckpt -> epoch), i.e. the cache belongs to another selection."""
    stem = Path(stem)
    npz, js = stem.with_suffix(".npz"), stem.with_suffix(".json")
    if not (npz.exists() and js.exists()):
        return None
    meta = json.loads(js.read_text())
    if epochs is not None and {k: m.get("epoch") for k, m in meta.items()} != dict(epochs):
        return None
    z = np.load(npz)
    out = {}
    for k, m in meta.items():
        d = {attr: {} for _, attr in _FIELDS}
        for key in z.files:
            ck, n, f = key.split("|")
            if ck != k:
                continue
            attr = dict(_FIELDS)[f]
            d[attr][n] = z[key]
        out[k] = StructGradResult(grads=d["grads"], values=d["values"],
                                  per_batch=d["per_batch"], meta=m)
    return out


def tag(mode: str, n_batches: int, batch_size: int, **overrides) -> str:
    """Cache tag, e.g. ``hsic_unrolled_K8_bs512`` (+ ``_<k><v>`` per override)."""
    t = f"{mode}_K{n_batches}_bs{batch_size}"
    for k, v in sorted(overrides.items()):
        if v is not None:
            t += f"_{k}{v}"
    return t
