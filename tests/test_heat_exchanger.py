from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from heat_exchanger import (
    ConstantCpFluid,
    HeatExchanger,
    RealFluid,
    effectiveness,
    exact_effectiveness,
    solve,
)

SIMPLE = HeatExchanger(
    hot=ConstantCpFluid(4188.0),
    cold=ConstantCpFluid(4473.0),
    m_hot=0.6,
    m_cold=0.6,
    T_hot_in=343.15,
    T_cold_in=298.15,
    UA=500 * np.pi,
)
REAL = replace(SIMPLE, hot=RealFluid("Water", 1e5), cold=RealFluid("CO2", 75e5))


@pytest.mark.parametrize("counterflow", [False, True])
@pytest.mark.parametrize("m_hot", [0.3, 0.6, 0.8837])
def test_constant_cp_matches_exact_effectiveness(counterflow, m_hot):
    hx = replace(SIMPLE, counterflow=counterflow, m_hot=m_hot)
    exact = exact_effectiveness(m_hot * 4188, 0.6 * 4473, hx.UA, counterflow)
    assert effectiveness(hx, solve(hx, 400).heat) == pytest.approx(exact, rel=1e-5)


def test_balanced_counterflow_formula_is_continuous():
    assert exact_effectiveness(1, 1, 2, True) == pytest.approx(
        exact_effectiveness(1, 1.0001, 2, True), rel=1e-3
    )


def test_constant_cp_converges_at_second_order():
    exact = exact_effectiveness(0.6 * 4188, 0.6 * 4473, SIMPLE.UA)
    errors = [abs(effectiveness(SIMPLE, solve(SIMPLE, n).heat) - exact) for n in (10, 20, 40)]
    assert errors[0] / errors[1] == pytest.approx(4, rel=0.02)
    assert errors[1] / errors[2] == pytest.approx(4, rel=0.02)


@pytest.mark.parametrize("counterflow", [False, True])
def test_real_fluids_agree_with_an_independent_ode_solver(counterflow):
    hx = replace(REAL, counterflow=counterflow)
    s = solve(hx, 400)
    direction = -1 if counterflow else 1

    def rhs(_, h):
        q = hx.UA * (hx.hot.temperature(h[0]) - hx.cold.temperature(h[1]))
        return [-q / hx.m_hot, direction * q / hx.m_cold]

    ode = solve_ivp(rhs, (0, 1), [s.h_hot[0], s.h_cold[0]], method="LSODA", rtol=1e-9, atol=1e-4)
    np.testing.assert_allclose(ode.y[:, -1], [s.h_hot[-1], s.h_cold[-1]], atol=2)


@pytest.mark.parametrize("counterflow", [False, True])
def test_energy_is_conserved_even_on_a_coarse_mesh(counterflow):
    hx = replace(REAL, counterflow=counterflow)
    s = solve(hx, 5)
    gained = hx.m_cold * abs(s.h_cold[-1] - s.h_cold[0])
    assert gained == pytest.approx(s.heat, rel=1e-8)
