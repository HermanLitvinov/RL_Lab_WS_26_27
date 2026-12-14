# LunarLander Abstraction Initial Workflow

This notebook compares different state abstractions for `LunarLander-v3` and evaluates the policies derived from them using Verigym and Stormpy.

## What the notebook does

The workflow:

1. Creates a `LunarLander-v3` environment.
2. Converts it to a Verigym generative environment.
3. Builds abstract models using:
   - `linspace` bins
   - `centered_pow` bins
   - 4, 6, or 8 bins per continuous observation dimension
4. Explores each abstraction with:
   - A randomized policy
   - An entropy-learning policy
5. Converts each learned model to a Stormpy MDP.
6. Computes a discounted-reward optimal scheduler.
7. Evaluates the resulting policy on the original environment.
8. Prints the visited-state count and mean episode return for every configuration.

## Requirements

- Python 3.13 or newer
- [`uv`](https://docs.astral.sh/uv/)
- A working Jupyter frontend

The project dependencies include Gymnasium, NumPy, Stormpy, Verigym, and IPykernel.

## Setup

From the repository root:

```bash
uv sync
```

Start Jupyter with:

```bash
uv run --with jupyter jupyter notebook src/rl_lab_ws_26_27/workflow.ipynb
```

If Gymnasium reports that LunarLander's Box2D dependencies are missing:

```bash
uv pip install "gymnasium[box2d]"
```

## Running the notebook

Run the cells from top to bottom.

The main experiment begins in the final loop and evaluates every combination of:

| Setting | Values |
|---|---|
| Binning method | `linspace`, `centered_pow` |
| Bins per dimension | 4, 6, 8 |
| Exploration policy | `random`, `entropy` |

With the current configuration, this produces 12 experiments.

The notebook prints output in this format:

```text
method | bins | policy | visited states / abstract states | return mean +- std
```

For example:

```text
linspace | 4 bins | random | visited 208/16384 | return -336.8 +- 150.3
```

The notebook also evaluates a randomized-policy baseline.

## Configuration

The experiment settings are defined near the top of the notebook:

```python
SEED = 42
TOTAL_STEPS = 500_000
N_ITERATIONS = 5
EVAL_EPISODES = 50
GAMMA = 0.99
```

- `SEED` controls environment resets and reproducibility.
- `TOTAL_STEPS` is the simulation budget for each abstraction.
- `N_ITERATIONS` controls entropy-policy refinement rounds.
- `EVAL_EPISODES` sets the number of original-environment episodes used for evaluation.
- `GAMMA` is the discounted-reward factor used by Stormpy.

The default experiment can be computationally expensive because it performs up to 500,000 simulation steps for each of 12 configurations. Reduce `TOTAL_STEPS`, `EVAL_EPISODES`, or the values in `GRANULARITIES` when testing.

## Abstraction details

The observation space has eight dimensions:

- Six continuous dimensions
- Two discrete dimensions

The mapper applies the selected binning method to the six continuous dimensions and uses two bins for each discrete dimension:

```python
[n] * 6 + [2, 2]
```

The action map is identity-mapped because LunarLander's action space is already discrete.

## Policy and model construction

For each mapper:

- `RandomizedPolicy` performs one exploration iteration.
- `EntropyLearningPolicy` performs `N_ITERATIONS` refinement rounds.
- `create_abstraction()` builds the abstract transition model.
- `build_stormpy_mdp()` converts the abstraction to a Stormpy MDP.
- `check_model_sparse()` computes a scheduler for:

```text
Rmax=?[Cdiscount=0.99]
```

The resulting scheduler is wrapped by `StormpyPolicy` and evaluated on the original environment.

## Results

The notebook keeps results in the in-memory `results` list and prints them during execution. It does not currently write results to a CSV or other persistent output file.

Saved notebook output may be from an earlier configuration. Re-run the main experiment loop to regenerate results for the current settings.

## Future features / TODOs

Prioritized work:

1. **Compare against a PPO domain baseline.** Train and evaluate a PPO policy on the same `LunarLander-v3` domain, then compare its mean return and variance with the abstraction-derived policies using identical seeds and evaluation budgets.

2. **Test different mappings and find the most reasonable ones.** Compare alternative state mappings, binning strategies, and granularity choices. Evaluate which mappings preserve useful distinctions while remaining compact enough to learn reliably.

3. **Compare state coverage with the same simulation budget.** Measure how much of the abstract state space each exploration strategy covers when given the same budget. Raw coverage should not be treated as automatically good: coverage of predefined unsafe or otherwise undesirable states is not necessarily useful, so assess whether the covered states are reasonable and relevant.

4. **Develop a measure for a good abstraction.** A candidate metric is the brute-force unsafe-trajectory rate:
   - Generate trajectories in the abstract model and the real environment.
   - Calculate the percentage of trajectories that contain a state with a predefined unsafe label.
   - Compare the two rates, ideally using the absolute difference between them.
   - A smaller difference indicates that the abstraction preserves unsafe-event behavior more accurately.

5. **Extend the existing `envwrappers` scaffold.** [`DomainRandomizationWrapper`](src/rl_lab_ws_26_27/utils/envwrappers.py) currently randomizes gravity, wind, turbulence, and wind enablement at reset. Future work should:
   - Add step-level perturbations so domain parameters can change during an episode.
   - Add recurrent context so policies can observe or retain information about the current domain parameters.
   - Evaluate policies across randomized domain variants to strengthen evidence of Sim2Real policy robustness.
