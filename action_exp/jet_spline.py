"""Piecewise cubic wrist trajectories in Bernstein coordinates on a time chain."""
import numpy as np

from .basis import clamped_bspline


def bernstein(u):
    u = np.asarray(u)
    return np.stack(((1-u)**3, 3*u*(1-u)**2, 3*u*u*(1-u), u**3), axis=-1)


def jet_matrix(breaks, order=2):
    knots = np.asarray(breaks, dtype=float)
    lengths = np.diff(knots)
    if knots.ndim != 1 or len(lengths) < 1 or not np.all(lengths > 0) or order not in (0, 1, 2):
        raise ValueError("Expected increasing breaks and continuity order 0, 1 or 2")
    rows = []
    for j in range(len(lengths)-1):
        left = np.array([[0, 0, 0, 1], [0, 0, -3, 3], [0, 6, -12, 6]])
        right = np.array([[1, 0, 0, 0], [-3, 3, 0, 0], [6, -12, 6, 0]])
        for d in range(order+1):
            row = np.zeros(4*len(lengths))
            row[4*j:4*j+4] = left[d]/lengths[j]**d
            row[4*j+4:4*j+8] = -right[d]/lengths[j+1]**d
            rows.append(row)
    return np.array(rows).reshape(-1, 4*len(lengths))


def chart(spans=5, samples=21):
    breaks = np.linspace(0, 1, spans+1)
    points = np.linspace(0, 1, samples)
    segment = np.minimum(np.searchsorted(breaks, points, side="right")-1, spans-1)
    decoder = np.zeros((samples, 4*spans))
    decoder[np.arange(samples)[:, None], 4*segment[:, None]+np.arange(4)] = bernstein(
        (points-breaks[segment])*spans)
    local = np.linspace(0, 1, 4)
    times = (np.arange(spans)[:, None]+local)/spans
    values = clamped_bspline(times.ravel(), spans+3).reshape(spans, 4, spans+3)
    extraction = np.linalg.solve(bernstein(local)[None], values).reshape(4*spans, spans+3)
    orth, _ = np.linalg.qr(extraction)
    return decoder, extraction, orth @ orth.T


def bisect_span(spans, selected):
    """Exact cubic Bernstein subdivision at the selected span's midpoint."""
    if not 0 <= selected < spans:
        raise ValueError("span outside chain")
    pieces = [np.eye(4*spans)[4*j:4*j+4] for j in range(spans)]
    p = pieces[selected]
    q = (p[:-1]+p[1:])/2
    r = (q[:-1]+q[1:])/2
    midpoint = (r[0]+r[1])/2
    pieces[selected:selected+1] = [np.stack((p[0],q[0],r[0],midpoint)),
                                   np.stack((midpoint,r[1],q[2],p[3]))]
    return np.vstack(pieces)
