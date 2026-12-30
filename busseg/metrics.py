"""Overlap, boundary, calibration and uncertainty metrics."""
from itertools import combinations
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.stats import spearmanr


def dice(p, g):
    s = p.sum() + g.sum()
    return 1.0 if s == 0 else float(2 * (p & g).sum() / s)


def iou(p, g):
    u = (p | g).sum()
    return 1.0 if u == 0 else float((p & g).sum() / u)


def hd95(p, g):
    """95th-percentile symmetric boundary distance in % of the image diagonal (nan if a mask is empty)."""
    if not p.any() or not g.any():
        return float("nan")
    ep, eg = p & ~binary_erosion(p), g & ~binary_erosion(g)
    d = np.concatenate([distance_transform_edt(~eg)[ep], distance_transform_edt(~ep)[eg]])
    return float(100 * np.percentile(d, 95) / np.hypot(*p.shape))


def disagreement(members, thr=0.5):
    """1 - mean pairwise Dice between ensemble members. Needs no ground truth."""
    m = members > thr
    if not m.any():
        return 1.0  # nothing found anywhere: treat as maximally uncertain
    return float(1 - np.mean([dice(a, b) for a, b in combinations(m, 2)]))


def entropy(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


class Reliability:
    """Pixel calibration over pixels with p > `floor` (easy background would swamp it otherwise).
    Lesion pixels at or below the floor are invisible to the ECE, so they are reported in `missed()`."""

    def __init__(self, bins=10, floor=0.01):
        self.edges, self.floor = np.linspace(0, 1, bins + 1), floor
        self.lesion = self.below = 0
        self.n, self.conf, self.pos = np.zeros(bins), np.zeros(bins), np.zeros(bins)

    def add(self, p, g):
        k = p > self.floor
        self.lesion += int(g.sum())
        self.below += int((g & ~k).sum())
        p, g = p[k], g[k]
        b = np.clip(np.digitize(p, self.edges) - 1, 0, len(self.n) - 1)
        for arr, w in ((self.n, None), (self.conf, p), (self.pos, g.astype(float))):
            arr += np.bincount(b, w, len(self.n))

    def curve(self):
        n = np.maximum(self.n, 1)
        return self.conf / n, self.pos / n, self.n

    def ece(self):
        c, a, n = self.curve()
        return float((np.abs(c - a) * n).sum() / max(n.sum(), 1))

    def missed(self):
        """Share of true lesion pixels that got a probability at or below the floor."""
        return self.below / max(self.lesion, 1)


def bootstrap_ci(values, groups, n=2000, seed=0):
    """Mean and 95% CI, resampling patients rather than images."""
    values, groups = np.asarray(values, float), np.asarray(groups)
    _, inv = np.unique(groups, return_inverse=True)
    s, c = np.bincount(inv, values), np.bincount(inv)
    pick = np.random.default_rng(seed).integers(0, len(s), (n, len(s)))
    means = s[pick].sum(1) / c[pick].sum(1)
    return float(values.mean()), *map(float, np.percentile(means, [2.5, 97.5]))


def risk_coverage(uncertainty, scores):
    """Mean score of the kept images when the most uncertain ones are referred to a human."""
    s = np.asarray(scores)[np.argsort(uncertainty, kind="stable")]
    return np.arange(1, len(s) + 1) / len(s), np.cumsum(s) / np.arange(1, len(s) + 1)


def uncertainty_quality(uncertainty, scores):
    return float(spearmanr(uncertainty, scores).statistic)
