"""Small-sample research regression with a structural prior and predictive uncertainty."""

from __future__ import annotations

import numpy as np

# Returns are fractions. Use the existing research round-trip cost as the
# minimum prior noise scale, not a minimum count or a trading restriction.
MODEL = "normal_inverse_gamma_ridge_v1"


class Posterior:
    """Conjugate ridge model, updated with additive sufficient statistics.

    The intercept starts at the fixed return forecast. Slopes start at zero.
    Bounded, fixed-unit covariates prevent a singleton or outlier from defining
    normalization or generating unbounded extrapolation. The Student-t interval
    is model-based predictive uncertainty, not an empirical confidence guarantee.
    """

    def __init__(self, baseline: float, scales: tuple[float, ...], ridge: float, cost: float):
        self.scales = np.asarray(scales)
        self.baseline = baseline
        self.precision = np.diag([1.0, *([ridge] * len(scales))])
        self.information = np.zeros(len(scales) + 1)
        self.squares = 0.0
        self.alpha = 2.0  # proper heavy-tailed prior with finite variance
        self.beta = cost**2
        self.count = 0

    def _design(self, x):
        return np.r_[1.0, np.tanh(np.asarray(x) / self.scales)]

    def update(self, x, net: float):
        z = self._design(x)
        y = net - self.baseline
        self.precision += np.outer(z, z)
        self.information += z * y
        self.squares += y * y
        self.count += 1

    def predict(self, x) -> tuple[float, dict]:
        z = self._design(x)
        coeff = np.linalg.solve(self.precision, self.information)
        dof = 2 * self.alpha + self.count
        residual = max(0.0, self.squares - float(self.information @ coeff))
        variance = (self.beta + residual / 2) / (dof / 2 - 1)
        leverage = float(z @ np.linalg.solve(self.precision, z))
        estimate = self.baseline + float(z @ coeff)
        return estimate, {
            "model": MODEL,
            "n": self.count,
            "prior_net": self.baseline,
            "mean_sd": float(np.sqrt(variance * leverage)),
            "predictive_sd": float(np.sqrt(variance * (1 + leverage))),
            "predictive_distribution": "Student-t",
            "degrees_of_freedom": dof,
            "coefficients": coeff.tolist(),
        }
