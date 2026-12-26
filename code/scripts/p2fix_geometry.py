"""E5J final-pixel decisions with separate numeric validation of eligible boxes."""

import numpy as np


def candidates(boxes, reference, threshold, *, scale=1.0, source=None, matrix=None, stats=None):
    raw = np.asarray(boxes)
    b = np.asarray(raw, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if b.ndim != 2 or b.shape[1] != 4 or ref.shape != (len(b),):
        raise ValueError("Invalid crop geometry shapes")
    if not np.isfinite(b).all() or not np.isfinite(ref).all() or (ref < 0).any():
        raise ValueError("Non-finite or negative crop geometry")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid affine scale")
    w, h = (b[:, 2:] - b[:, :2]).T
    if ((w < 0) | (h < 0)).any() or ((ref == 0) & (w > 0) & (h > 0)).any():
        raise ValueError("Inverted crop or missing reference area")
    # Match historical pixel gates exactly, including float32 rounding at edges.
    x, y = (raw[:, 2:] - raw[:, :2]).T
    size = (x > 2) & (y > 2)
    idx = np.flatnonzero(size)
    eligible = np.zeros(len(b), bool)
    eligible[idx] = np.maximum(x[idx] / y[idx], y[idx] / x[idx]) < 20
    idx = np.flatnonzero(eligible)
    ratio = np.zeros(len(b), np.float64)
    ref64 = ref[idx] * float(scale) ** 2
    r = w[idx] * h[idx] / ref64
    if stats is not None:
        stats["size_rejected"] += int((~size).sum())
        stats["aspect_rejected"] += int(size.sum() - len(idx))
        stats["roundoff_clamped"] += int((r > 1).sum())
    if not np.isfinite(r).all():
        raise ValueError("Non-finite area ratio")
    for j in np.flatnonzero(r > 1.001):
        i = idx[j]
        detail = f"row={i} ratio={r[j]:.10g} box={b[i].tolist()} reference={ref64[j]}"
        if r[j] > 1.01 or source is None or matrix is None:
            raise ValueError("Invalid crop area " + detail)
        # Replay only suspect transformations from the pre-affine (already
        # Mosaic-clipped) box. The reference stays the original uncut area.
        corners = np.asarray(source[i], np.float64).reshape(2, 2)
        exact = np.clip(corners @ matrix[:2, :2].T + matrix[:2, 2], 0.0, 640.0)
        expected = np.prod(exact[1] - exact[0]) / ref64[j]
        if not (0 <= expected <= 1.001 and np.allclose(exact.ravel(), b[i], atol=0.0005, rtol=0)):
            raise ValueError("Inconsistent affine geometry " + detail + f" replay={expected}")
        if stats is not None:
            stats["affine_rechecked"] += 1
    ratio[idx] = np.minimum(r, 1.0)
    # Keep original float32 decisions exactly at the cumulative threshold.
    edge = idx[np.abs(r - threshold) < 1e-5]
    if len(edge):
        orig = np.asarray(reference)[edge] * scale**2
        ratio[edge] = np.clip((x[edge] * y[edge]) / orig, 0.0, 1.0)
    return eligible & (ratio > threshold), ratio
