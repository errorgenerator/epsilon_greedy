# Monte Carlo RL on a Grid World

First principles, from-scratch implementation of Monte Carlo control on a small grid world. The agent explores with an epsilon-greedy behavior policy and learns action-value estimates Q(s, a) from complete episodes.

This project is based on the excellent reinforcement learning video by Gonkee on YouTube:

- Monte Carlo RL (Gonkee): https://youtu.be/VnpRp7ZglfA?list=PLSDyzzW_Cuu37H4qyxudA9pC_rFX3y8Xs


## What this does

- Builds a 5×5 grid with a Start (S), End/Goal (E), and several obstacles (X)
- Runs many episodes of interaction with epsilon-greedy exploration
- Computes discounted returns G_t for each episode
- Updates action-values Q(s, a) using every-visit Monte Carlo with a constant step size alpha
- Decays epsilon over time (after first success or after a threshold) to become more greedy
- Prints a simple visualization of the learned greedy policy as arrows


## Quick start

Prerequisites:
- Python 3.12+

Run it:

```bash
# From the project folder
python main.py
```

You should see logs about the training process and a final "learned actions" visualization, e.g. something like:

```
Preferred Actions for Grid:
['S', 'X', '→', '→', '↓']
['↓', 'X', '→', '→', '↓']
['↓', '→', '→', 'X', '↓']
['→', 'X', 'X', 'X', '↓']
['→', '→', '→', 'X', 'E']
```

Note: Arrows are the greedy actions after training and will vary with randomness and hyperparameters.


## Configuration

Most knobs live in `consts.py`:

- GRID_ROWS / GRID_COLS: grid size (default 5×5)
- MAX_EPOCHS: number of training episodes
- MAX_MOVES: max steps per episode before it stops
- INITIAL_EPSILON: starting exploration probability
- EPSILON_DECAY_FACTOR: multiplicative decay per episode once decay starts
- EPSILON_DECAY_THRESHOLD: begin decaying if the goal hasn’t been found by this many runs
- EPSILON_MIN_VALUE: lower bound for epsilon
- GAMMA: discount factor for returns
- ALPHA: step size for MC updates of Q(s, a)
- DEFAULT_REWARD: reward per step for valid moves
- BUMP_INTO_WALL_REWARD: reward when attempting to move into walls/obstacles/out of bounds
- END_REWARD: reward on reaching the goal
- SEED: RNG seed for reproducibility
- LOG_LEVEL: set to 'INFO' or 'DEBUG' for more detail

The specific obstacle layout and the Start/End cells are defined in `main.py`. To try other maps, edit that section.


## How it works (high level)

1) Environment and actions
- `Grid` is a row-major 2D array, indexed as `grid[y][x]`
- Cells can be `EMPTY`, `START`, `END`, or `OBSTACLE`
- The agent can take `UP`, `DOWN`, `LEFT`, `RIGHT` (in `actions.py`)

2) Behavior policy and episodes
- Epsilon-greedy: with probability epsilon pick a random action, otherwise pick the action with the highest current Q(s, a)
- An episode ends on reaching the `END` cell or after `MAX_MOVES`

3) Returns and updates
- After an episode, compute discounted returns G_t backward with discount gamma
- Every-visit Monte Carlo update for each visited (s, a):
	Q(s, a) ← Q(s, a) + alpha [G_t − Q(s, a)]
- This uses a constant step size alpha instead of averaging over all returns

4) Epsilon schedule
- Epsilon decay starts once the agent first reaches the goal, or after `EPSILON_DECAY_THRESHOLD` episodes
- epsilon is decayed multiplicatively down to `EPSILON_MIN_VALUE`


## Project structure

- `main.py` – Builds the map, runs training, prints results
- `grid.py` – Grid, cells, action-value storage, and visualization helpers
- `actions.py` – Discrete action enum
- `consts.py` – Hyperparameters and logging config
- `sample_trajectory.py` – Episode data structures and return bookkeeping
- `pyproject.toml` – Project metadata (no external dependencies)


## Example grid (initial)

Initial map as set in `main.py` (rows shown top to bottom):

```
Grid:
['S', 'X', '0', '0', '0']
['0', 'X', '0', '0', '0']
['0', '0', '0', 'X', '0']
['0', 'X', 'X', 'X', '0']
['0', '0', '0', 'X', 'E']
```

Legend: S = start, E = end, X = obstacle, 0 = empty


## Tips and tweaks

- Set `LOG_LEVEL = "DEBUG"` in `consts.py` to see detailed step-by-step moves
- Increase `MAX_EPOCHS` if learning seems slow; lower `INITIAL_EPSILON` to be greedier earlier
- Try different obstacle layouts to create mazes or dead-ends
- Tune `ALPHA` and `GAMMA` to balance learning stability and credit assignment


## Attribution

This project idea and overall structure were inspired by Gonkee’s RL video series:
- https://youtu.be/VnpRp7ZglfA?list=PLSDyzzW_Cuu37H4qyxudA9pC_rFX3y8Xs

