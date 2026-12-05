"""Typological distances between languages from URIEL-style feature vectors.

Fixes versus the original: missing features ('--') are NOT treated as 0.0. Distances use only features observed in BOTH languages,
with the coverage reported, and a minimum overlap is required. The degenerate one-pair Procrustes step is replaced by a guarded
version that refuses under-determined problems. Note: the `lang2vec` package ships the original URIEL data; URIEL+ is a separate
release, so check which one you are using before naming it in a paper.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

logger = logging.getLogger(__name__)
FEATURE_SETS = ("syntax_average", "phonology_average")


def _import_lang2vec():
    """Import the real lang2vec package even when run from a console script.

    lang2vec installs a stray `lang2vec.py` into the environment's bin/ directory. A console script puts bin/ first on
    sys.path, so a plain `import lang2vec` picks up that file instead of the package and then fails looking for data
    files under bin/data/. Hide the script directory while importing. (Tests that use CliRunner or call functions
    directly never see this; it only appears when the real `urdu-rag` executable runs.)
    """
    import os
    import sys

    script_dir = os.path.dirname(os.path.abspath(sys.argv[0])) if sys.argv and sys.argv[0] else None
    saved = list(sys.path)
    try:
        if script_dir:
            sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != script_dir]
        import lang2vec.lang2vec as l2v
    except ModuleNotFoundError as exc:
        raise RuntimeError("lang2vec is unavailable. Install `urdu-rag[typology]` (it pins setuptools<81 because lang2vec "
                           "imports pkg_resources)") from exc
    finally:
        sys.path[:] = saved
    return l2v


def lang2vec_features(lang: str, feature_sets: Sequence[str] = FEATURE_SETS) -> np.ndarray:
    """Feature vector with NaN for missing values (lazy import of lang2vec)."""
    l2v = _import_lang2vec()
    parts: list[float] = []
    for fs in feature_sets:
        vec = l2v.get_features([lang], fs)[lang]
        parts += [float("nan") if str(x) == "--" else float(x) for x in vec]
    return np.array(parts, dtype=np.float64)


@dataclass(frozen=True)
class DistanceResult:
    anchor: str
    n_features: int            # features observed in both languages
    coverage: float            # n_features / total features
    mean_abs_diff: float       # lower = more similar


def observed_only_distance(a: np.ndarray, b: np.ndarray, min_overlap: int = 20) -> tuple[float, int]:
    """Mean absolute difference over features observed in both vectors. NaN if overlap < min_overlap."""
    mask = ~np.isnan(a) & ~np.isnan(b)
    n = int(mask.sum())
    if n < min_overlap:
        return float("nan"), n
    return float(np.abs(a[mask] - b[mask]).mean()), n


class TypologicalAligner:
    def __init__(self, target_lang: str, anchors: Sequence[str],
                 feature_fn: Callable[[str], np.ndarray] = lang2vec_features, min_overlap: int = 20):
        self.target, self.anchors, self._fn, self.min_overlap = target_lang, list(anchors), feature_fn, min_overlap

    def compute_distances(self) -> list[DistanceResult]:
        t = self._fn(self.target)
        out = []
        for a in self.anchors:
            av = self._fn(a)
            d, n = observed_only_distance(t, av, self.min_overlap)
            out.append(DistanceResult(a, n, n / len(t), d))
        out.sort(key=lambda r: (np.isnan(r.mean_abs_diff), r.mean_abs_diff))
        return out

    def closest(self) -> DistanceResult:
        res = [r for r in self.compute_distances() if not np.isnan(r.mean_abs_diff)]
        if not res:
            raise ValueError("no anchor has enough co-observed features; lower min_overlap or use other feature sets")
        return res[0]


def procrustes_align(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Orthogonal map W minimising ||X W - Y||_F for paired embeddings X, Y of shape (n_pairs, dim).

    Requires n_pairs >= dim: with fewer pairs the solution is under-determined (the original code used ONE pair of feature
    vectors, which gives a rank-1 problem and an arbitrary rotation). Typical use is aligning static word embeddings of two
    languages from a bilingual dictionary of thousands of pairs, NOT aligning typology feature vectors.
    """
    from scipy.linalg import orthogonal_procrustes

    X, Y = np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64)
    if X.shape != Y.shape or X.ndim != 2:
        raise ValueError("X and Y must be 2-D arrays of identical shape")
    if X.shape[0] < X.shape[1]:
        raise ValueError(f"under-determined: {X.shape[0]} pairs for dimension {X.shape[1]}; need at least as many pairs as dimensions")
    W, _ = orthogonal_procrustes(X, Y)
    return W