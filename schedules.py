"""Pour schedules Q(t).

Every factory takes its settings and returns a function Q(t) -> float.
Pass that function to Params(schedule=...); rhs calls it as p.schedule(t).
Any plain function or lambda of t works too, as long as it never returns
a negative value.
"""

import numpy as np
from scipy.integrate import quad


def constant(Q0):
    """Q(t) = Q0."""
    if Q0 < 0:
        raise ValueError("Q0 must be non-negative")

    def Q(t):
        return Q0
    return Q


def ramp(Q0, Q1, t_end):
    """Linear change from Q0 at t=0 to Q1 at t=t_end (held at Q1 after)."""
    if Q0 < 0 or Q1 < 0:
        raise ValueError("Q0 and Q1 must be non-negative")

    def Q(t):
        frac = min(t / t_end, 1.0)
        return Q0 + (Q1 - Q0) * frac
    return Q


def sinusoid(Q_mean, A, omega):
    """Q(t) = Q_mean + A sin(omega t). Needs A <= Q_mean so Q never goes negative."""
    if not 0 <= A <= Q_mean:
        raise ValueError("need 0 <= A <= Q_mean")

    def Q(t):
        return Q_mean + A * np.sin(omega * t)
    return Q


def smooth_pulses(Q_on, period, duty, width):
    """Smoothed on/off pulses.

    On for a fraction `duty` of each period, centred on t = 0, period, 2*period, ...
    `width` sets edge sharpness: small (e.g. 0.01) is nearly sharp on/off,
    large (e.g. 0.5) is gentle. Smooth everywhere, so adaptive solvers handle it.

    Construction: cos(2*pi*t/period) > cos(pi*duty) exactly on the 'on' part of
    each period; tanh turns that comparison into a smooth 0 -> 1 switch.
    """
    if Q_on < 0:
        raise ValueError("Q_on must be non-negative")
    if period <= 0:
        raise ValueError("period must be positive")
    if not 0 < duty < 1:
        raise ValueError("duty must be in (0, 1)")
    if width <= 0:
        raise ValueError("width must be positive")

    threshold = np.cos(np.pi * duty)

    def Q(t):
        x = (np.cos(2 * np.pi * t / period) - threshold) / width
        return Q_on * 0.5 * (1.0 + np.tanh(x))
    return Q


# --- Helpers -----------------------------------------------------------------

def total_water(schedule, t_end):
    """Integral of Q over [0, t_end], in pore volumes."""
    value, _ = quad(schedule, 0.0, t_end, limit=500)
    return value


def scaled_to_water(schedule, W, t_end):
    """Rescale any schedule so it pours exactly W over [0, t_end].

    Use this to compare schedules fairly: same total water, different timing.
    """
    factor = W / total_water(schedule, t_end)

    def Q(t):
        return factor * schedule(t)
    return Q