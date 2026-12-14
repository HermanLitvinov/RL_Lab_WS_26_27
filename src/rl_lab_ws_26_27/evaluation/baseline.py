import numpy as np
import stable_baselines3 as sb3 
import matplotlib.pyplot as plt
import gymnasium as gym

from pathlib import Path
from gymnasium import Env
from stable_baselines3.common.callbacks import BaseCallback

class EpisodeRewardCallback(BaseCallback):
    """ 
    class to record accumulated rewards over episodes parallel to training
    """
    def __init__(self) -> None:
        super().__init__()
        self.episode_rewards : list[float] = []
    
    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            episode = info.get("episode")
            if episode is not None:
                self.episode_rewards.append(float(episode["r"]))
        return True

    @property
    def highest_reward(self) -> float | None:
        if not self.episode_rewards:
            return None
        return max(self.episode_rewards)


def train_baseline(
    env: Env, # Important: the environment mustr be wrapped with Monitor/Vecmonitor wrapper, otherwise info["episode"]  would not exist
     *,
    model_path : str | Path ="models/ppo_lunarlander.zip",
    force_retrain=False,
    total_timesteps: int = 1_000_000,
    seed: int = 0
) -> tuple[sb3.PPO, EpisodeRewardCallback]:
    """ 
    Function trains PPO on the lunar lander environment with discrete action space. 
    All hyperparameters are taken from [RL Zoo]()
    Save the model in `models/` and record the collected rewards as json
    """
    # ToDo: 
    # 1. check if instance of Monitor
    # 2. check if rewards exist, return rewards
    model_path = Path(model_path)

    if model_path.exists() and not force_retrain:
        model = sb3.PPO.load(model_path, env=env)
        return model, EpisodeRewardCallback()
    model = sb3.PPO(
        policy="MlpPolicy", 
        env=env,
        seed=seed,
        n_steps=1024,
        batch_size=64,
        gae_lambda=0.98,
        gamma=0.999,
        n_epochs=4,
        ent_coef=0.01
    )

    callback = EpisodeRewardCallback()
    model.learn(
        total_timesteps=total_timesteps,
        callback=callback,
    )

    model_path.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    return model, callback

def plot_training_performance(rewards: list[float]) -> None: # ToDo
    pass

