"""Tests for the 1D coffee-bed model.  Run with:  pytest -v

rhs-level tests check single calls to rhs against numbers worked out by hand.
Simulation-level tests check whole runs against exact results.
"""

import numpy as np
import pytest

import model
import schedules
from simulate import simulate


def split(sol, p):
    """c (N, n_t), s (N, n_t), M (n_t,) from a solver result."""
    N = p.N
    return sol.y[:N], sol.y[N:2 * N], sol.y[2 * N]


def invariant(sol, p):
    """dz * sum(c + s/gamma) + M at every saved time. Should stay 1/gamma."""
    c, s, M = split(sol, p)
    return p.dz * (c.sum(axis=0) + s.sum(axis=0) / p.gamma) + M


# --- rate law -------------------------------------------------------------------

def test_rate_hand_value():
    # 0.9 * (0.9 - 0.2) * (1 - 0.2) = 0.504
    assert model.rate(0.2, 0.9, 1.0) == pytest.approx(0.504)


def test_rate_brakes():
    """Each factor of R switches extraction off on its own."""
    assert model.rate(0.3, 0.0, 1.0) == 0.0   # grains empty
    assert model.rate(0.5, 0.5, 1.0) == 0.0   # grain and water balanced, s = r c
    assert model.rate(1.0, 0.7, 0.2) == 0.0   # water saturated


# --- rhs-level tests (no solver) ---------------------------------------------

def test_rhs_two_box_example():
    """Worked example: hand-computed rates for a 2-box bed."""
    p = model.Params(schedule=schedules.constant(1.0), Da=1.0, r=1.0, phi_s=0.8, N=2)
    y = np.array([0.2, 0.4,   # c0, c1
                  0.9, 0.8,   # s0, s1
                  0.0])       # M
    expected = [0.104, -0.208, -0.126, -0.048, 0.4]
    np.testing.assert_allclose(model.rhs(0.0, y, p), expected, rtol=1e-12)


def test_rhs_no_dissolving():
    """Da = 0: grains don't change, water only moves with the flow."""
    p = model.Params(schedule=schedules.constant(1.0), Da=0.0, N=2)
    y = np.array([0.2, 0.4, 0.9, 0.8, 0.0])
    dydt = model.rhs(0.0, y, p)
    # dc_i = -(F_{i+1} - F_i)/dz with F = (0, 0.2, 0.4), dz = 0.5
    np.testing.assert_allclose(dydt[:2], [-0.4, -0.4], rtol=1e-12)
    np.testing.assert_allclose(dydt[2:4], [0.0, 0.0], atol=1e-15)
    assert dydt[4] == pytest.approx(0.4)


def test_rhs_conserves_instantaneously():
    """For ANY state: dz*sum(dc) + dz*sum(ds)/gamma + dM = 0.

    Random state, non-default parameters, so lucky cancellations can't hide a bug.
    """
    rng = np.random.default_rng(0)
    p = model.Params(schedule=schedules.constant(1.7), Da=3.2, r=0.6, phi_s=0.7, N=50)
    y = np.concatenate([rng.uniform(0, 1, p.N), rng.uniform(0, 1, p.N), [0.3]])
    dydt = model.rhs(0.0, y, p)
    dc, ds, dM = dydt[:p.N], dydt[p.N:2 * p.N], dydt[2 * p.N]
    total = p.dz * dc.sum() + p.dz * ds.sum() / p.gamma + dM
    assert abs(total) < 1e-12


# --- simulation-level tests ---------------------------------------------------

def test_initial_state():
    p = model.Params(schedule=schedules.constant(1.0), N=20, t_end=1.0)
    c, s, M = split(simulate(p), p)
    np.testing.assert_array_equal(c[:, 0], 0.0)
    np.testing.assert_array_equal(s[:, 0], 1.0)
    assert M[0] == 0.0


def test_conservation_over_run():
    """Total coffee (water + grains + cup) never changes."""
    p = model.Params(schedule=schedules.constant(1.0))
    sol = simulate(p)
    drift = np.max(np.abs(p.gamma * invariant(sol, p) - 1.0))
    assert drift < 1e-8


def test_conservation_with_time_varying_pour():
    p = model.Params(schedule=schedules.smooth_pulses(2.0, 1.0, 0.5, 0.05))
    sol = simulate(p)
    drift = np.max(np.abs(p.gamma * invariant(sol, p) - 1.0))
    assert drift < 1e-8


def test_states_stay_physical():
    """0 <= c <= 1 and 0 <= s <= 1 throughout (small solver slack allowed)."""
    p = model.Params(schedule=schedules.constant(1.0), Da=5.0)
    c, s, M = split(simulate(p), p)
    eps = 1e-8
    assert c.min() > -eps and c.max() < 1 + eps
    assert s.min() > -eps and s.max() < 1 + eps


def test_no_pour_equilibrium():
    """Q = 0: every box is a sealed jar and settles at the hand-computed balance.

    Along c + s/gamma = 1/gamma, R first hits zero at c* = min(1, 1/(r + gamma)).
    Defaults r = 0.3, phi_s = 0.7 give gamma = 0.09/0.7, so c* = 1 (water saturates
    first) and s* = 1 - gamma.
    """
    p = model.Params(schedule=schedules.constant(0.0), N=10, t_end=50.0)
    c, s, M = split(simulate(p), p)
    c_star = min(1.0, 1.0 / (p.r + p.gamma))
    s_star = 1.0 - p.gamma * c_star
    np.testing.assert_allclose(c[:, -1], c_star, atol=1e-4)
    np.testing.assert_allclose(s[:, -1], s_star, atol=1e-4)
    # all boxes identical, and nothing reaches the cup
    assert np.ptp(c[:, -1]) < 1e-12
    assert M[-1] == 0.0


# --- analytic steady state: linear rate, frozen grains ------------------------
# r = 0 makes gamma = 0 (grains never deplete, s stays 1) and turns the rate law
# into R = s^2 (1 - c) = 1 - c, the linear warm-up rate. No extra flag needed.

def _steady_linear_run(N, Da=1.0, Q=1.0):
    p = model.Params(schedule=schedules.constant(Q), Da=Da, r=0.0, N=N, t_end=30.0)
    c, s, M = split(simulate(p), p)
    return p, c[:, -1]


def test_discrete_steady_state_exact():
    """Setting dc_i/dt = 0 by hand gives 1 - c_i = (1 + a)^-(i+1), a = Da*dz/Q.

    Tests the code with no discretization error involved: must match to
    solver tolerance.
    """
    Da, Q = 1.0, 1.0
    p, c_end = _steady_linear_run(N=50, Da=Da, Q=Q)
    a = Da * p.dz / Q
    i = np.arange(p.N)
    expected = 1.0 - (1.0 + a) ** -(i + 1)
    np.testing.assert_allclose(c_end, expected, atol=1e-7)


def test_first_order_convergence():
    """Continuum steady state c(z) = 1 - exp(-Da z / Q), compared at each box's
    outflow face. First-order upwind: halving dz should halve the error."""
    Da, Q = 1.0, 1.0
    errors = []
    for N in (25, 50, 100, 200):
        p, c_end = _steady_linear_run(N=N, Da=Da, Q=Q)
        z_face = (np.arange(N) + 1) * p.dz
        exact = 1.0 - np.exp(-Da * z_face / Q)
        errors.append(np.max(np.abs(c_end - exact)))
    ratios = np.array(errors[:-1]) / np.array(errors[1:])
    assert np.all((ratios > 1.8) & (ratios < 2.2)), f"ratios {ratios}"