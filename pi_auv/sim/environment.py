"""Ocean environment: currents, bathymetry, temperature and pressure."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from pi_auv.config import EnvironmentConfig
from pi_auv.mathutil import GRAVITY


@dataclass
class Bathymetry:
    """Analytic seafloor model: base depth + linear slope + sinusoidal ridges."""

    base_depth: float = 40.0
    slope_x: float = 0.0
    slope_y: float = 0.0
    ridge_amplitude: float = 0.0
    ridge_wavelength: float = 50.0
    obstacles: list[tuple[float, float, float, float]] = field(default_factory=list)

    def depth_at(self, x: float, y: float) -> float:
        depth = self.base_depth + self.slope_x * x + self.slope_y * y
        if self.ridge_amplitude:
            k = 2.0 * math.pi / self.ridge_wavelength
            depth -= self.ridge_amplitude * math.sin(k * x) * math.cos(k * y)
        for ox, oy, radius, height in self.obstacles:
            d = math.hypot(x - ox, y - oy)
            if d < radius:
                depth -= height * (1.0 - d / radius)
        return max(depth, 0.0)

    def add_obstacle(self, x: float, y: float, radius: float, height: float) -> None:
        if radius <= 0 or height <= 0:
            raise ValueError("obstacle radius and height must be positive")
        self.obstacles.append((x, y, radius, height))


class CurrentModel:
    """Depth-dependent current with optional Gauss-Markov gusts."""

    def __init__(self, base_ned: tuple[float, float, float], noise_std: float = 0.0, decay_depth: float = 50.0, rng: np.random.Generator | None = None, correlation_time: float = 20.0) -> None:
        self.base = np.array(base_ned, dtype=float)
        self.noise_std = noise_std
        self.decay_depth = decay_depth
        self.correlation_time = correlation_time
        self.rng = rng or np.random.default_rng(0)
        self._gust = np.zeros(3)

    def step(self, dt: float) -> None:
        if self.noise_std <= 0:
            return
        beta = dt / self.correlation_time
        self._gust += -beta * self._gust + self.rng.normal(0.0, self.noise_std * math.sqrt(2 * beta), 3)
        self._gust[2] *= 0.1

    def at(self, depth: float) -> np.ndarray:
        scale = math.exp(-max(depth, 0.0) / self.decay_depth) if self.decay_depth > 0 else 1.0
        return (self.base + self._gust) * scale


class Environment:
    def __init__(self, config: EnvironmentConfig, bathymetry: Bathymetry | None = None) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.bathymetry = bathymetry or Bathymetry(base_depth=config.seafloor_depth_m)
        self.current = CurrentModel(config.current_ned, config.current_noise, rng=self.rng)

    @property
    def density(self) -> float:
        return self.config.water_density

    def step(self, dt: float) -> None:
        self.current.step(dt)

    def pressure_at(self, depth: float) -> float:
        return self.config.surface_pressure_pa + self.density * GRAVITY * max(depth, 0.0)

    def temperature_at(self, depth: float) -> float:
        """Simple thermocline between 10 and 20 m."""
        surface = self.config.water_temp_c
        if depth <= 10.0:
            return surface
        if depth >= 20.0:
            return surface - 6.0
        return surface - 6.0 * (depth - 10.0) / 10.0

    def seafloor_depth(self, x: float, y: float) -> float:
        return self.bathymetry.depth_at(x, y)

    def altitude(self, x: float, y: float, depth: float) -> float:
        return self.seafloor_depth(x, y) - depth

    def water_velocity(self, depth: float) -> np.ndarray:
        return self.current.at(depth)
