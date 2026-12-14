import numpy as np 
import gymnasium as gym

class DomainRandomizationWrapper(gym.Wrapper):
    """ Wrapper for Domain randomization when resetting environment"""
    def __init__(
        self,
        env,
        gravity_range=(-11.5, -8.5),
        wind_power_range=(0.0, 20.0),
        turbulence_power_range=(0.0, 2.0),
        enable_wind_probability=0.5,
    ):
        super().__init__(env)
        self.gravity_range = gravity_range
        self.wind_power_range = wind_power_range
        self.turbulence_power_range = turbulence_power_range
        self.enable_wind_probability = enable_wind_probability

    def reset(self, *, seed=None, options=None):
        rng = np.random.default_rng(seed)
        # unwrap the environment to toggle its properties
        lunar = self.unwrapped
        lunar.gravity = float(rng.uniform(*self.gravity_range))
        lunar.wind_power = float(rng.uniform(*self.wind_power_range))
        lunar.turbulence_power = float(rng.uniform(*self.turbulence_power_range))
        lunar.enable_wind = bool(rng.random() < self.enable_wind_probability)
        return super().reset(seed=seed, options=options)