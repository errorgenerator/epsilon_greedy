"""Discrete actions the agent can take in the grid world."""

from enum import Enum

class Actions(Enum):
    """Actions available to the agent (cardinal moves)."""
    UP = 0
    DOWN = 1
    RIGHT = 2
    LEFT = 3