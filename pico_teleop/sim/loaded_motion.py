"""Opt-in offline timing of loaded dual-arm paths. Angles in radians, time in s.

The 17 coordinates are left arm, left wrist, right arm (6+5+6).
Geometry, contact and speed validation belong to the caller.
"""
import numpy as np

ARMS = np.r_[0:6, 11:17]
WRIST = np.arange(6, 11)


def interval_motion(times, positions):
    """Signed interval velocities and centered accelerations for bounded joints."""
    t = np.asarray(times, dtype=float)
    q = np.asarray(positions, dtype=float)
    if t.ndim != 1 or len(t) < 3 or q.shape != (len(t), 17):
        raise ValueError("Expected at least three samples of 17 joints")
    dt = np.diff(t)
    if not (np.isfinite(q).all() and np.isfinite(t).all() and (dt > 0).all()):
        raise ValueError("Invalid positions or non-increasing timestamps")
    delta = np.diff(q, axis=0)
    # Unwrapping a bounded URDF joint could hide an actual branch change.
    if np.any(np.abs(delta) >= np.pi):
        raise ValueError("Ambiguous joint wrap or branch jump")
    v = delta / dt[:, None]
    return v, 2 * np.diff(v, axis=0) / (dt[:-1] + dt[1:])[:, None]


def retime_loaded(stage, positions, dt, *, smooth=True, tick=0.03, onset=1.0):
    """Stretch the lift edges and transfer onset. Return samples and reference.

    In linear mode each original chord is traversed at a constant speed.
    Quintic mode uses shared knot derivatives, including a stationary C2
    junction at the apex. The onset factor scales the outgoing tangent
    at the first transfer knot when a tighter spatial corridor is needed.
    Unchanged grasp/release stages are never resampled.
    """
    from scipy.interpolate import BPoly, make_interp_spline

    q = np.asarray(positions, dtype=float)
    if not 0 < onset <= 1:
        raise ValueError("Transfer onset factor must be in (0, 1]")
    if stage not in ("lift", "transfer") or not np.isfinite([dt, tick]).all():
        raise ValueError("Invalid stage or duration")
    if tick <= 0 or dt < tick or abs(dt / tick - round(dt / tick)) > 1e-8:
        raise ValueError("Command tick must divide the original interval")
    interval_motion(np.arange(len(q)) * dt, q)
    spans = np.full(len(q) - 1, float(dt))
    spans[0] *= 2
    if stage == "lift":
        spans[-1] *= 2
    knots = np.r_[0., spans.cumsum()]
    if smooth:
        slopes = np.diff(q, axis=0) / spans[:, None]
        velocity = np.zeros_like(q)
        velocity[1:-1] = (slopes[1:] + slopes[:-1]) / 2
        velocity[1] = slopes[1]
        if stage == "lift":
            velocity[-2] = slopes[-2]
        else:
            velocity[-1] = slopes[-1]
            velocity[1] *= onset
        # Keep every Bernstein control in the chord's componentwise bounds.
        # With zero knot acceleration the far control is q + 2*dt*v/5.
        left, right = slopes[:-1], slopes[1:]
        cap = 2.45 * np.minimum(abs(left), abs(right))
        velocity[1:-1] = np.where(left * right > 0,
                                  np.clip(velocity[1:-1], -cap, cap), 0.)
        data = [[x, v, np.zeros(17)] for x, v in zip(q, velocity)]
        curve = BPoly.from_derivatives(knots, data)
        # Evaluate relative to the first vertex per span to avoid 1-ulp
        # overshoot on a constant segment exactly on a URDF stop.
        local = BPoly(curve.c - q[:-1], knots, extrapolate=False)

        def curve(t, nu=0):
            idx = np.clip(np.searchsorted(knots, t, side="right") - 1, 0, len(q) - 2)
            if nu:
                return local(t, nu=nu)
            return q[idx] + local(t)
    else:
        curve = make_interp_spline(knots, q, k=1)
    samples = curve(np.linspace(0., knots[-1], round(knots[-1] / tick) + 1))
    samples[np.rint(knots / tick).astype(int)] = q
    return samples, curve

