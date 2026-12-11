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

## Optional dataset cell

The final notebook cell is an unfinished optional experiment for generating a dataset from random starts and building a model from that dataset.

It references `verigym_env` and `abstraction_mapper`, which are not created by the preceding cells. Skip this cell unless those variables are defined or the cell is adapted for the current workflow.
```