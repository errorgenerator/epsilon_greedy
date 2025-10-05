"""Constant values used for training and runtime behavior.

Includes:
- Grid dimensions and RL hyperparameters
- Reproducibility seed
- Logging level configuration
"""

MAX_EPOCHS = 20000
GRID_ROWS = 5
GRID_COLS = 5
INITIAL_EPSILON = 0.9
EPSILON_DECAY_FACTOR = 0.01
EPSILON_DECAY_THRESHOLD = 200
EPSILON_MIN_VALUE = 0.01
GAMMA = 0.7
MAX_MOVES = 40
DEFAULT_REWARD = -1
BUMP_INTO_WALL_REWARD = -2
END_REWARD = 0
ALPHA = 0.1
SEED = 1234

# Logging configuration: one of 'CRITICAL','ERROR','WARNING','INFO','DEBUG','NOTSET'
LOG_LEVEL = "INFO"