"""Second-order wrist rotation jets and ordered-increment diagnostics (float64)."""
import numpy as np


def hat(x):
    x, y, z = np.moveaxis(np.asarray(x, dtype=float), -1, 0)
    zero = np.zeros_like(x)
    return np.stack((zero, -z, y, z, zero, -x, -y, x, zero), axis=-1).reshape(x.shape + (3, 3))


def exp_so3(x):
    x = np.asarray(x, dtype=float)
    angle = np.linalg.norm(x, axis=-1)[..., None, None]
    k = hat(x)
    return np.eye(3) + np.sinc(angle / np.pi) * k + 0.5 * np.sinc(angle / (2*np.pi))**2 * (k @ k)


def log_regular(r):
    """Principal logarithm vector, rejecting increments within 1e-5 rad of the cut."""
    skew = 0.5 * (r - r.swapaxes(-1, -2))
    axis_sine = skew[..., [2, 0, 1], [1, 2, 0]]
    angle = np.arctan2(np.linalg.norm(axis_sine, axis=-1), (np.trace(r, axis1=-2, axis2=-1)-1)/2)
    if np.any(angle >= np.pi - 1e-5):
        raise ValueError("ambiguous rotation near the logarithm cut")
    return axis_sine / np.sinc(angle[..., None] / np.pi)


def rotation6d_columns(values):
    """Decode two near-orthonormal exported columns, then take their polar factor."""
    a, b = np.split(np.asarray(values, dtype=float), 2, axis=-1)
    m = np.stack((a, b, np.cross(a, b)), axis=-1)
    if np.any(~np.isfinite(m)) or np.max(np.abs(m.swapaxes(-1, -2) @ m - np.eye(3))) > 1e-3:
        raise ValueError("invalid rotation6d columns")
    u, _, vh = np.linalg.svd(m)
    return u @ vh


def jet(rotation, body_velocity, body_acceleration):
    """Matrix coefficients of 1, epsilon, epsilon squared in physical time."""
    omega = hat(body_velocity)
    return np.stack((rotation, rotation @ omega,
                     0.5 * rotation @ (omega @ omega + hat(body_acceleration))))


def ordered_error(r0, r1, r2):
    """Geodesic endpoint error in radians for adding two recorded log increments."""
    u = log_regular(r0.T @ r1)
    v = log_regular(r1.T @ r2)
    target = r0.T @ r2
    relative = exp_so3(u+v).T @ target
    sine = np.linalg.norm((relative - relative.T)[[2, 0, 1], [1, 2, 0]])/2
    error = np.arctan2(sine, (np.trace(relative)-1)/2)
    return float(error), float(np.linalg.norm(np.cross(u, v)))


def shared_endpoint(left, right):
    """Symmetric local join target for two (rotation, body omega, body alpha) jets."""
    rl, wl, al = left
    rr, wr, ar = right
    midpoint = rl @ exp_so3(0.5 * log_regular(rl.T @ rr))
    return (midpoint, midpoint.T @ (rl @ wl + rr @ wr) / 2,
            midpoint.T @ (rl @ al + rr @ ar) / 2)


def transported_attention(rotations, queries, keys, values, allowed):
    """One vector head in local wrist frames. 'allowed' indexes query rows and key columns."""
    allowed = np.asarray(allowed, dtype=bool)
    n = len(rotations)
    if rotations.shape != (n, 3, 3) or any(x.shape != (n, 3) for x in (queries, keys, values)):
        raise ValueError("expected one rotation and three body vectors per token")
    if allowed.shape != (n, n) or not allowed.any(axis=1).all():
        raise ValueError("each query requires an allowed key")
    world_q = (rotations @ queries[..., None])[..., 0]
    world_k = (rotations @ keys[..., None])[..., 0]
    world_v = (rotations @ values[..., None])[..., 0]
    scores = np.where(allowed, world_q @ world_k.T / np.sqrt(3), -np.inf)
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return weights, (rotations.swapaxes(-1, -2) @ (weights @ world_v)[..., None])[..., 0]
