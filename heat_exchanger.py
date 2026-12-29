"""1D finite element model of a two-fluid heat exchanger.

SI units throughout: K, J/kg, kg/s, W. Position x runs from 0 to 1 along the
exchanger, and the hot fluid always enters at x = 0.
"""

from dataclasses import dataclass

import numpy as np
from CoolProp.CoolProp import PropsSI
from scipy.sparse import coo_array
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class ConstantCpFluid:
    """Idealised fluid whose enthalpy is h = cp * T."""

    cp_value: float

    def enthalpy(self, T):
        return self.cp_value * np.asarray(T, dtype=float)

    def temperature(self, h):
        return np.asarray(h, dtype=float) / self.cp_value

    def cp(self, h):
        return np.full_like(h, self.cp_value, dtype=float)


@dataclass(frozen=True)
class RealFluid:
    """Fluid at constant pressure, with properties from CoolProp."""

    name: str
    pressure: float

    def enthalpy(self, T):
        return PropsSI("H", "T", T, "P", self.pressure, self.name)

    def temperature(self, h):
        return PropsSI("T", "H", h, "P", self.pressure, self.name)

    def cp(self, h):
        return PropsSI("C", "H", h, "P", self.pressure, self.name)


@dataclass(frozen=True)
class HeatExchanger:
    hot: ConstantCpFluid | RealFluid
    cold: ConstantCpFluid | RealFluid
    m_hot: float
    m_cold: float
    T_hot_in: float
    T_cold_in: float
    UA: float
    counterflow: bool = False


@dataclass(frozen=True)
class Solution:
    x: np.ndarray
    h_hot: np.ndarray
    h_cold: np.ndarray
    T_hot: np.ndarray
    T_cold: np.ndarray
    heat: float  # total heat transferred, W
    iterations: int


def solve(hx, n, tol=1e-9, max_iterations=50):
    """Solve for the nodal enthalpies on n equal elements with Newton's method."""
    x = np.linspace(0, 1, n + 1)
    direction = -1 if hx.counterflow else 1

    # Unknowns: hot enthalpies at 0..n, then cold enthalpies at n+1..2n+1.
    left = np.arange(n)
    hot_l, hot_r = left, left + 1
    cold_l, cold_r = hot_l + n + 1, hot_r + n + 1
    cold_inlet = 2 * n + 1 if hx.counterflow else n + 1
    hot_rows, cold_rows, bc_rows = left, left + n, np.array([2 * n, 2 * n + 1])

    rows = np.concatenate([np.repeat(hot_rows, 4), np.repeat(cold_rows, 4), bc_rows])
    element_cols = np.column_stack([hot_l, hot_r, cold_l, cold_r]).ravel()
    cols = np.concatenate([element_cols, element_cols, [0, cold_inlet]])

    h_hot_in = float(hx.hot.enthalpy(hx.T_hot_in))
    h_cold_in = float(hx.cold.enthalpy(hx.T_cold_in))
    h = np.concatenate([np.full(n + 1, h_hot_in), np.full(n + 1, h_cold_in)])
    half_UA = hx.UA / n / 2
    heat_scale = hx.UA * abs(hx.T_hot_in - hx.T_cold_in)

    for iteration in range(1, max_iterations + 1):
        h_hot, h_cold = h[: n + 1], h[n + 1 :]
        T_hot, T_cold = hx.hot.temperature(h_hot), hx.cold.temperature(h_cold)
        gap = T_hot - T_cold
        q = half_UA * (gap[:-1] + gap[1:])  # heat crossing the wall per element

        residual = np.concatenate([
            hx.m_hot * np.diff(h_hot) + q,
            direction * hx.m_cold * np.diff(h_cold) - q,
            [h[0] - h_hot_in, h[cold_inlet] - h_cold_in],
        ])

        # At constant pressure dT/dh = 1/cp, which gives the exact Jacobian.
        dT_hot, dT_cold = 1 / hx.hot.cp(h_hot), 1 / hx.cold.cp(h_cold)
        dq = np.column_stack([
            dT_hot[:-1], dT_hot[1:], -dT_cold[:-1], -dT_cold[1:],
        ]) * half_UA
        hot_block = dq + hx.m_hot * np.array([-1, 1, 0, 0])
        cold_block = -dq + direction * hx.m_cold * np.array([0, 0, -1, 1])
        values = np.concatenate([hot_block.ravel(), cold_block.ravel(), [1, 1]])
        jacobian = coo_array((values, (rows, cols)), shape=(2 * n + 2, 2 * n + 2))

        step = spsolve(jacobian.tocsr(), -residual)
        h = h + step
        if np.abs(step).max() * max(hx.m_hot, hx.m_cold) < tol * heat_scale:
            break
    else:
        raise RuntimeError(f"Newton did not converge in {max_iterations} iterations")

    h_hot, h_cold = h[: n + 1], h[n + 1 :]
    return Solution(
        x=x,
        h_hot=h_hot,
        h_cold=h_cold,
        T_hot=hx.hot.temperature(h_hot),
        T_cold=hx.cold.temperature(h_cold),
        heat=hx.m_hot * (h_hot[0] - h_hot[-1]),
        iterations=iteration,
    )


def effectiveness(hx, heat):
    """Heat transferred divided by the most the inlet conditions could allow."""
    hot_limit = hx.m_hot * (hx.hot.enthalpy(hx.T_hot_in) - hx.hot.enthalpy(hx.T_cold_in))
    cold_limit = hx.m_cold * (hx.cold.enthalpy(hx.T_hot_in) - hx.cold.enthalpy(hx.T_cold_in))
    return heat / min(hot_limit, cold_limit)


def exact_effectiveness(C_hot, C_cold, UA, counterflow=False):
    """Textbook effectiveness-NTU formula for constant heat capacity rates."""
    C_min, C_max = min(C_hot, C_cold), max(C_hot, C_cold)
    ntu, r = UA / C_min, C_min / C_max
    if not counterflow:
        return (1 - np.exp(-ntu * (1 + r))) / (1 + r)
    if np.isclose(r, 1):
        return ntu / (1 + ntu)
    decay = np.exp(-ntu * (1 - r))
    return (1 - decay) / (1 - r * decay)
