"""Turn per-frame landmark probabilities into one boundary per study.

The classifier alone is noisy: gastric pools can score as high as the real pylorus.
The pylorus / ileocecal valve are also *transitions* — the view changes abruptly —
so the boundary score multiplies the smoothed landmark probability by a temporal
change score (cosine distance between the mean backbone features of the frames
before and after a candidate point). This picks the transition that both looks like
the landmark and actually changes the scene.

Anatomical-order prior: the pylorus is searched in the first 60% of the study and
the ileocecal valve in the last 10% (in every annotated Kvasir study the valve is
at the very end).
"""
import numpy as np

WINDOWS = {"pylorus": (0.0, 0.60), "ileocecal_valve": (0.90, 1.0)}
MIN_CONF = {"pylorus": 0.35, "ileocecal_valve": 0.45}


def smooth(vals, k=7):
    if len(vals) == 0:
        return np.array([])
    half = k // 2
    return np.array([np.mean(vals[max(0, i - half):min(len(vals), i + half + 1)])
                     for i in range(len(vals))])


def change_score(feats, w=8):
    """Cosine distance between mean features of the w frames before/after i."""
    n = len(feats)
    if n == 0:
        return np.zeros(0)
    norm = np.linalg.norm(feats, axis=1, keepdims=True)
    f = feats / np.maximum(norm, 1e-9)
    out = np.zeros(n)
    for i in range(n):
        a = f[max(0, i - w):i]
        b = f[i:min(n, i + w)]
        if len(a) == 0 or len(b) == 0:
            continue
        ca, cb = a.mean(0), b.mean(0)
        out[i] = 1.0 - float(ca @ cb / max(1e-9, np.linalg.norm(ca) * np.linalg.norm(cb)))
    return out


def pick_boundary(probs_col, feats, kind):
    """Return (index, confidence, score) of the best boundary, or (None, 0, 0)."""
    n = len(probs_col)
    if n == 0:
        return None, 0.0, 0.0
    sm = smooth(probs_col)
    ch = change_score(feats)
    p95 = float(np.percentile(ch, 95)) if len(ch) else 1.0
    chn = ch / max(1e-6, p95)
    # a mild tie-breaker: among frames that all look like the landmark, prefer the
    # one where the scene actually changes; a strong weight over-fires on motion
    score = sm * (1.0 + 0.2 * chn)

    lo_f, hi_f = WINDOWS[kind]
    lo, hi = int(lo_f * n), max(int(lo_f * n) + 1, int(hi_f * n))
    k = lo + int(np.argmax(score[lo:hi]))
    if sm[k] < MIN_CONF[kind]:
        return None, 0.0, 0.0
    return k, float(sm[k]), float(score[k])
