"""Data structures to record a single episode (trajectory)."""

from actions import Actions
from grid import CellState


class TrajectoryEntry():
    """A single (state, action, next_state, reward, return) record."""
    
    # The state the action was taken in
    state: CellState
    
    # The action that was taken
    action: Actions
    
    # The state that resulted from the action
    next_state: CellState
    
    # The reward that was achieved due to the action
    reward: float
    
    # The return (Cumulative reward / reward over time)
    return_value: float
    
    
    def __init__(self, state: CellState, action: Actions, next_state: CellState, reward: float, return_value: float = 0.0):
        """Initialize a TrajectoryEntry."""
        self.state = state
        self.action = action 
        self.next_state = next_state
        self.reward = reward
        self.return_value = return_value
    
class SampleTrajectory():
    """A collection of entries representing one episode and its total return."""
    
    entries: list[TrajectoryEntry]
    cumulative_reward: float
    
    
    def __init__(self):
        self.entries = []
        self.cumulative_reward = 0.0