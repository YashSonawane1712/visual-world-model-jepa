"""Pendulum-v1 wrapper: the model-facing path returns ONLY RGB frames.

Numerical state is exposed through the separate `eval_state()` method, which is used
exclusively for evaluation logging (physical diagnostics / linear probe / alignment checks).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from PIL import Image

_RESAMPLE = {"area": Image.BOX, "bilinear": Image.BILINEAR, "lanczos": Image.LANCZOS}

# Pendulum-v1 physics constants (Gymnasium defaults); used only by the alignment check.
G, M, L, DT, MAX_SPEED, MAX_TORQUE = 10.0, 1.0, 1.0, 0.05, 8.0, 2.0


class PendulumVisualEnv:
    def __init__(self, image_size: int = 64, interpolation: str = "area"):
        self.image_size = image_size
        self.resample = _RESAMPLE[interpolation]
        self.env = gym.make("Pendulum-v1", render_mode="rgb_array")

    def _frame(self) -> np.ndarray:
        img = self.env.render()  # (500, 500, 3) uint8
        pil = Image.fromarray(img).resize((self.image_size, self.image_size), self.resample)
        return np.asarray(pil, dtype=np.uint8)

    def reset(self, seed: int) -> np.ndarray:
        self.env.reset(seed=int(seed))  # numerical observation is discarded on purpose
        return self._frame()

    def step(self, action: np.ndarray):
        a = np.asarray(action, dtype=np.float32).reshape(1)
        _obs, reward, terminated, truncated, _info = self.env.step(a)  # _obs discarded on purpose
        return self._frame(), float(reward), bool(terminated), bool(truncated)

    def eval_state(self) -> tuple[float, float]:
        """EVALUATION ONLY: (theta, theta_dot) of the simulator."""
        th, thd = self.env.unwrapped.state
        return float(th), float(thd)

    def close(self) -> None:
        self.env.close()


def pendulum_next_state(theta: np.ndarray, theta_dot: np.ndarray, torque: np.ndarray):
    """Re-implementation of Pendulum-v1 dynamics (used to verify action/frame alignment)."""
    u = np.clip(torque, -MAX_TORQUE, MAX_TORQUE)
    new_thd = theta_dot + (3 * G / (2 * L) * np.sin(theta) + 3.0 / (M * L**2) * u) * DT
    new_thd = np.clip(new_thd, -MAX_SPEED, MAX_SPEED)
    return theta + new_thd * DT, new_thd


def angle_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Circular absolute difference |atan2(sin(a-b), cos(a-b))|."""
    d = a - b
    return np.abs(np.arctan2(np.sin(d), np.cos(d)))
