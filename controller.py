"""Joint-space PD controller for the 2-DOF planar robotic arm."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class PDController:
    """Proportional-Derivative torque controller in joint space.

    Computes control torque:
        tau = kp * (q_target - q) - kd * qd
    """

    kp: np.ndarray
    kd: np.ndarray
    torque_limit: float | None = 50.0

    def __init__(
        self,
        kp: Sequence[float] = (40.0, 18.0),
        kd: Sequence[float] = (10.0, 2.8),
        torque_limit: float | None = 50.0,
    ) -> None:
        self.kp = np.asarray(kp, dtype=float)
        self.kd = np.asarray(kd, dtype=float)
        if self.kp.shape != self.kd.shape:
            raise ValueError(
                f"kp shape {self.kp.shape} does not match kd shape {self.kd.shape}"
            )
        self.torque_limit = torque_limit

    def compute(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        q_target: np.ndarray,
        qd_target: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute joint control torques."""
        q_err = np.asarray(q_target, dtype=float) - np.asarray(q, dtype=float)
        if qd_target is None:
            qd_err = -np.asarray(qd, dtype=float)
        else:
            qd_err = np.asarray(qd_target, dtype=float) - np.asarray(qd, dtype=float)

        tau = self.kp * q_err + self.kd * qd_err
        if self.torque_limit is not None:
            tau = np.clip(tau, -self.torque_limit, self.torque_limit)
        return tau
