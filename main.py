"""Grid-world RL example using every-visit Monte Carlo control.

Builds a grid, explores with an epsilon-greedy policy, and updates Q(s,a)
based on episode returns.
"""

import logging
import random

from actions import Actions
from consts import ALPHA, BUMP_INTO_WALL_REWARD, DEFAULT_REWARD, END_REWARD, EPSILON_DECAY_FACTOR, EPSILON_DECAY_THRESHOLD, EPSILON_MIN_VALUE, GRID_ROWS, GRID_COLS, INITIAL_EPSILON, GAMMA, MAX_EPOCHS, MAX_MOVES, SEED, LOG_LEVEL
from grid import CellState, Grid, Cell, CellValues
from sample_trajectory import SampleTrajectory, TrajectoryEntry

def take_action(cellstate: CellState, action: Actions, grid: Grid) -> tuple[CellState, int, CellValues]:
    """Apply action to state on grid, returning (next_state, reward, next_cell_value)."""
    logging.debug("Taking action %s from (%d,%d)", action, cellstate.x, cellstate.y)
    # choose the next state based on the provided action.
    current_cell: Cell = grid[cellstate.y][cellstate.x]
    
    new_x = cellstate.x
    new_y = cellstate.y
    
    if action == Actions.UP:
        logging.debug("Trying to go UP")
        new_y -= 1
    elif action == Actions.DOWN:
        logging.debug("Trying to go DOWN")
        new_y += 1
    elif action == Actions.RIGHT:
        logging.debug("Trying to go RIGHT")
        new_x += 1
    elif action == Actions.LEFT:
        logging.debug("Trying to go LEFT")
        new_x -= 1
    # check if we can move this way.
    
    if new_y < 0: 
        # Out of bounds for the map
        logging.debug("BUMPED INTO WALL (top edge)")
        return(current_cell.get_state(), BUMP_INTO_WALL_REWARD, current_cell.value) 
    if new_x < 0:
        logging.debug("BUMPED INTO WALL (left edge)")
        return(current_cell.get_state(), BUMP_INTO_WALL_REWARD, current_cell.value) 
    
    try:
        selected_cell: Cell = grid[new_y][new_x]
        if selected_cell.value == CellValues.OBSTACLE:
            # This means we cannot move this way.
            # return the current cell and a reward of -1
            logging.debug("BUMPED INTO WALL (obstacle)")
            return (current_cell.get_state(), BUMP_INTO_WALL_REWARD, current_cell.value) 
        elif selected_cell.value == CellValues.END:
            # We have reached the end
            return (selected_cell.get_state(), END_REWARD, selected_cell.value)
        else:
            # We have simply moved one cell in the selected direction.
            logging.debug("Successfully moved to (%d,%d)", new_x, new_y)
            return (selected_cell.get_state(), DEFAULT_REWARD, selected_cell.value)
    except IndexError:
        # This means we have bumped into the edge of the map.
        logging.debug("BUMPED INTO WALL (right/bottom edge)")
        return (current_cell.get_state(), BUMP_INTO_WALL_REWARD, current_cell.value)
            

def explore(start_state: CellState, grid: Grid, epsilon: float, max_moves: int = MAX_MOVES) -> SampleTrajectory:
    """Run a single episode using epsilon-greedy behavior policy."""
    current_sample_trajectory = SampleTrajectory()
    
    # the initial state is always at the Start position
    current_state = start_state
    for move in range(max_moves):
        logging.debug("Move %d/%d", move+1, max_moves)
        random_exploration_chance = random.uniform(0,1)
        if random_exploration_chance < epsilon:
            # Explore randomly (probability = epsilon)
            logging.debug("Exploring at random (epsilon=%.3f, draw=%.3f)", epsilon, random_exploration_chance)
            # randomly explore and choose a move at random.
            next_action = random.choice(list(Actions))
            previous_state = current_state
            logging.debug("In Cell (%d,%d): random action %s", current_state.x, current_state.y, next_action)
            current_state, current_reward, cell_value = take_action(current_state, next_action, grid)
        else:
            logging.debug("Selecting Action greedily...")
            # Act greedily (probability = 1 - epsilon)
            # Select the highest rated action from the list of action-value records of the cell.
            current_cell: Cell = grid[current_state.y][current_state.x]
            props: dict[Actions, float] = current_cell.get_props().get_action_values()
            
            # Select the max value for the next action to take.
            # Break ties uniformly at random to avoid bias toward the first enum value.
            max_value = max(props.values())
            best_actions = [a for a, v in props.items() if v == max_value]
            next_action: Actions = random.choice(best_actions)
            
            logging.debug("In Cell (%d,%d): greedy action %s (Qmax=%.4f)", current_state.x, current_state.y, next_action, max_value)
            
            # then act on it
            previous_state = current_state
            current_state, current_reward, cell_value = take_action(current_state, next_action, grid)
            logging.debug("Result: next=(%d,%d) reward=%s cell=%s", current_state.x, current_state.y, current_reward, cell_value)
            
        # Now that we have taken action, we need to record it and check if we have reached the end state
        
        # First, record the result of the current action
        current_sample_trajectory.entries.append(
            TrajectoryEntry(
                state=previous_state,
                action=next_action,
                next_state=current_state,
                reward=current_reward,
            )
        )
        
        # Next, check if our last action resulted in us reaching the
        # END-Cell
        if cell_value == CellValues.END:
            # break here
            logging.info("REACHED END CELL in %d moves.", move+1)
            return current_sample_trajectory
    
    # After MAX_MOVES, return the trajectory if the end has not been reached.
    return current_sample_trajectory

def calculate_cumulative_reward_for_run(sample_trajectory: SampleTrajectory, gamma: float) -> SampleTrajectory:
    """Compute returns G_t for each entry in the trajectory."""
    cumulative_reward = 0.0
    # entries are ordered chronologically here
    # The calculation is: (reward_of_current_entry*gamma)+reward_of_previous_entry
    for current_entry in reversed(sample_trajectory.entries):
        cumulative_reward = current_entry.reward + gamma * cumulative_reward
        current_entry.return_value = cumulative_reward
    sample_trajectory.cumulative_reward = cumulative_reward
    return sample_trajectory

def fill_state_and_action_values_in_grid(sample_trajectory: SampleTrajectory, grid: Grid, alpha: float = 0.1) -> Grid:
    """Every-visit Monte Carlo update of Q(s,a) with step-size alpha."""
    for entry in sample_trajectory.entries:
        # For each entry, shift the state-values of the corresponding cell 
        # towards entry.return_value (G_t) by factor alpha.
        state = entry.state
        action_that_was_taken = entry.action
        return_value = entry.return_value
        cell_to_edit: Cell = grid[state.y][state.x]
        
        # now calculate the new action-value for the cell
        action_values = cell_to_edit.probs.get_action_values()
        
        action_value = action_values.get(action_that_was_taken) 
        action_value = action_value + (return_value - action_value)* alpha
        
        action_values[action_that_was_taken] = action_value
        cell_to_edit.probs.set_action_values(action_values)
        grid[state.y][state.x] = cell_to_edit
    
    return grid
        
        
        

def train(num_epochs: int, grid: Grid, start_cell: Cell, end_cell: Cell, epsilon: float, epsilon_decay: float, decay_threshold: int, epsilon_min_value: float, gamma: float, max_moves: int = MAX_MOVES, alpha: float = 0.1) -> tuple[list[SampleTrajectory], Grid]:
    """Train the agent and fill the grid with action-values. Returns (trajectories, grid)."""
    logging.info("Beginning training run with %d epochs", num_epochs)
    current_epsilon = epsilon
    current_grid = grid
    trajectories: list[SampleTrajectory] = []
    epsilon_can_decay = False
    # Begin exploring the grid and generate a sample trajectory
    for run in range(num_epochs):
        logging.debug("##############################################")
        logging.info(
            "Run %d/%d | epsilon=%.4f max_moves=%d gamma=%.3f alpha=%.3f",
            run + 1,
            num_epochs,
            current_epsilon,
            max_moves,
            gamma,
            alpha,
        )
        sample_trajectory: SampleTrajectory = explore(
            start_state=start_cell.get_state(),
            grid=current_grid,
            epsilon=current_epsilon,
            max_moves=max_moves
            )
        # Calculate the results of the run
        logging.debug("Calculating cumulative reward for run...")
        sample_trajectory = calculate_cumulative_reward_for_run(sample_trajectory=sample_trajectory, gamma=gamma)
        
        # Record the 'goodness' of each action for each cell to update policy.
        logging.debug("Updating grid...")
        current_grid = fill_state_and_action_values_in_grid(sample_trajectory=sample_trajectory, grid=current_grid, alpha=alpha)
        
        # If we find a solution where we have reached the end cell, we want to initiate epsilon decay immediately
        # Use the last entry's next_state to determine where we ended up after the final action
        last_visited_cell: CellState = sample_trajectory.entries[-1].next_state
        if not epsilon_can_decay:
            if last_visited_cell.x == end_cell.state.x and last_visited_cell.y == end_cell.state.y:
                logging.info("A run managed to find the END-cell! Beginning epsilon decay.")
                epsilon_can_decay = True
                # End cell reached, begin decaying epsilon
                if current_epsilon > epsilon_min_value:
                    current_epsilon = current_epsilon - (current_epsilon*epsilon_decay)
                else:
                    # keep epsilon at at least 0.01 to retain some randomness
                    current_epsilon = epsilon_min_value
            elif run >= decay_threshold:
                logging.info("Decay threshold reached. Beginning epsilon decay.")
                epsilon_can_decay = True
                # This means that the max number of runs without changes to epsilon has been reached
                # without ever finding the end cell
                # so we can try relying more on the information already accumulated in the grid at this point
                if current_epsilon > epsilon_min_value:
                    current_epsilon = current_epsilon - (current_epsilon*epsilon_decay)
                else:
                    current_epsilon = epsilon_min_value
        else:
            if current_epsilon > epsilon_min_value:
                current_epsilon = current_epsilon - (current_epsilon*epsilon_decay)
            else:
                current_epsilon = epsilon_min_value
        
        trajectories.append(sample_trajectory)
    
    # After everything has been done,
    # return the grid and the list of sample trajectories
    return (trajectories, grid)

def demonstrate():
    """Placeholder for interactive visualization/demo."""
    pass


def main():
    """Build the grid, train the agent, and print summary results."""
    logging.basicConfig(level=getattr(logging, LOG_LEVEL.upper(), logging.INFO), format='%(levelname)s | %(message)s')
    random.seed(SEED)
    
    # Initialize the Grid
    # syntax is grid[y][x]
    grid = Grid(GRID_ROWS, GRID_COLS)

# First Wall
    grid[0][1] = Cell(0,1,CellValues.OBSTACLE)
    grid[1][1] = Cell(1,1,CellValues.OBSTACLE)
    grid[2][3] = Cell(2,3,CellValues.OBSTACLE)

# Second Wall
    grid[3][3] = Cell(3,3,CellValues.OBSTACLE)
    grid[4][3] = Cell(4,3,CellValues.OBSTACLE)

# Third Wall
    grid[3][2] = Cell(3,2,CellValues.OBSTACLE)
    grid[3][1] = Cell(3,1,CellValues.OBSTACLE)

# Start and End
    grid[0][0] = Cell(0,0,CellValues.START)
    grid[4][4] = Cell(4,4,CellValues.END)
    start: Cell = grid[0][0]
    end: Cell = grid[4][4]
    
    logging.info("GRID TO EXPLORE")
    logging.info("%s", grid.visualize())
    logging.info("%s", grid.visualize_preferred_actions())
    
    # actual learning process.
    trajectories, trained_grid = train(
        num_epochs=MAX_EPOCHS,
        grid=grid,
        start_cell=start,
        end_cell=end,
        epsilon=INITIAL_EPSILON,
        epsilon_decay=EPSILON_DECAY_FACTOR,
        decay_threshold=EPSILON_DECAY_THRESHOLD,
        epsilon_min_value=EPSILON_MIN_VALUE,
        gamma=GAMMA,
        max_moves=MAX_MOVES,
        alpha=ALPHA,
    )
    
    logging.info("TRAINING COMPLETE!")
    logging.info("LEARNED ACTIONS:")
    logging.info("%s", trained_grid.visualize_preferred_actions())
    
    

if __name__ == "__main__":
    main()