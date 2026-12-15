from pathlib import Path
import imageio.v2 as imageio

import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

from ..utils.envwrappers import DomainRandomizationWrapper


class EpisodeRewardCallback(BaseCallback):
    """ 
    class to record accumulated rewards over episodes parallel to training
    """
    def __init__(self) -> None:
        super().__init__()
        self.episode_rewards : list[float] = []
    
    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            episode = info.get("episode")
            if episode is not None:
                self.episode_rewards.append(float(episode["r"]))
        return True

    @property
    def highest_reward(self) -> float | None:
        if not self.episode_rewards:
            return None
        return max(self.episode_rewards)


def make_lunar_lander_env(
    *,
    render_mode: str | None = None,
    randomize: bool = False,
    monitor: bool = False
) -> gym.Env:
    """
    Create a monitored LunarLander environment

    randomize = True enables reset-time domain randomization only.
    """
    env = gym.make(
        "LunarLander-v3",
        continuous=False,
        render_mode=render_mode
    )

    # for policy stress test(sim2real robustness) future feature
    if randomize:
        env = DomainRandomizationWrapper(env)

    if monitor:
        # environment has to be wrapped in Monitor/VecMonitor to access episodes["r"]
        env = Monitor(env)

    return env

def _best_model_path(model_path: str | Path) -> Path:
    """Return the path used by EvalCallback's best-model output"""
    model_path = Path(model_path)
    return model_path.parent / "best_model" / "best_model.zip"

def load_best_model(
    model_path: str | Path, 
    *,
    env: gym.Env | None = None
) -> PPO:
    """Load the model selected by EvalCallback"""
    path = _best_model_path(model_path)

    if not path.exists():
        raise FileNotFoundError(f"No best model found at {path}. Train baseline first")

    return PPO.load(path, env)


def train_baseline(
    env: gym.Env, 
    eval_env: gym.Env,
    *,
    # can be further discarded, now used only for learning curve output and saving the model params after training. Not the best model
    # but the implementation of saving the best model would have to be adjusted. Now: dependent on the model_path
    model_path : str | Path ="models/ppo_lunarlander.zip", 
    force_retrain=False,
    total_timesteps: int = 1_000_000,
    seed: int = 0,
    eval_freq: int = 10_000,
    n_eval_episodes: int = 10,
    record_episode_rewards: bool = False
) -> tuple[PPO, EpisodeRewardCallback | None]:
    """ 
    Function trains PPO on the lunar lander environment with discrete action space. 
    All hyperparameters are taken from [RL Zoo]()
    Save the model in `models/` and record the collected rewards as json
    """
    
    assert env is not eval_env, "Training and eval envs must be separate"

    assert eval_freq > 0, "invalid eval_freq"
    assert eval_freq <= total_timesteps, "invalid eval_freq"

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    best_dir = model_path.parent / "best_model"
    best_dir.mkdir(parents=True, exist_ok=True)
    best_path = best_dir / "best_model.zip"

    if best_path.exists() and not force_retrain:
        return load_best_model(model_path, env=env), None

    model = PPO(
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

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(best_dir),
        log_path=str(best_dir),
        eval_freq=eval_freq, # budget param. If vec_env is used -> eval_freq = max(eval_freq//n_evs, 1)
        n_eval_episodes=n_eval_episodes, # budget param
        deterministic=True,
        render=False,
        verbose=1
    )

    callbacks = [eval_callback]
    reward_callback = None

    if record_episode_rewards:
        reward_callback = EpisodeRewardCallback()
        callbacks.append(reward_callback)

    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
    )
    
    model.save(model_path)

    best_model = load_best_model(model_path, env=env)
    return best_model, reward_callback

def _action_for_policy(policy, observation, env: gym.Env):
    """
    Get an action from either PPO or other policy.
    Future: abstraction comparison
    """
    if hasattr(policy, "predict"):
        action, _ = policy.predict(observation, deterministic=True)
    elif hasattr(policy, "get_action"):
        action = policy.get_action(observation)
    else:
        raise TypeError("Policy must provide action selection interface")
    
    if isinstance(env.action_space, gym.spaces.Discrete):
        return int(np.asarray(action).item())

    return action

# signature, not clear, whether we will need this or not in future
# we could use that to compare baseline's performance with abstract policy
# and stress testing the policy on randomized envs
def evaluate_policy(
    policy, 
    env, 
    *,
    episodes: int = 100,
    seed: int = 0,
):
    pass

def render_policy(
    policy, 
    env: gym.Env,
    *, 
    seed: int = 0,
    max_steps: int = 1_000
) -> tuple[list[np.ndarray], float]:
    """Run and render one deterministic episode"""
    obs, _ = env.reset(seed=seed)
    frames: list[np.ndarray] = []
    episode_return = 0.0

    for _ in range(max_steps):
        action = _action_for_policy(policy, obs, env)
        obs, reward, terminated, truncated, _ = env.step(action)
        episode_return += float(reward)

        frame = env.render()
        if frame is not None:
            frames.append(np.asarray(frame))

        if terminated or truncated:
            break
    
    return frames, episode_return


def plot_training_performance(rewards: list[float], window: int=50, 
                              save_path: str | Path | None = None) -> None: # ToDo
    if not rewards:
        print("no training rewards to plot (model was loaded but not trained)")
        return
    r = np.asarray(rewards, dtype=float)
    plt.figure(figsize=(7,3))
    plt.plot(r, alpha=0.25, label="episode return")
    if len(r) >= window:
        smooth = np.convolve(r, np.ones(window) / window, mode="valid")
        plt.plot(np.arange(window - 1, len(r)), smooth, label=f"mean of last {window}")
    plt.axhline(200, ls="--", c="gray", lw=1, label="solved (200)")
    plt.xlabel("training episode"); plt.ylabel("return"); plt.title("PPO learning curve")
    plt.legend(); plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120)
    plt.show()  # renders inline in Jupyter; no-op on a non-interactive backend
    plt.close()


def save_frames(
    frames: list[np.ndarray],
    output_path: str | Path = "../../visuals/lunar_lander.mp4", 
    *,
    fps: int = 30
) -> Path:
    """
    Save rendered RGB frames as a GIF or MP4
    """
    output_path = Path(output_path)

    if not frames:
        raise ValueError("no frames to save")

    
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rgb_frames = [
        np.asarray(frame, dtype=np.uint8)
        for frame in frames
    ]

    suffix = output_path.suffix.lower()

    if suffix == ".gif":
        imageio.mimwrite(
            str(output_path),
            rgb_frames,
            fps=fps,
            loop=0
        )

    elif suffix == ".mp4":
        imageio.mimwrite(
            str(output_path),
            rgb_frames,
            fps=fps,
            codec="libx264",
            quality=8,
            pixelformat="yuv420p",
            macro_block_size=1
        )
    else:
        raise ValueError("unsupported output format. Use .gif or .mp4")

    return output_path

