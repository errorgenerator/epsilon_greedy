"""Grid world environment primitives.

Provides:
- CellValues: semantic labels for cells
- CellState: (x,y) coordinate holder with a scalar state value
- Cell: container for a state's value and its action-value map
- Grid: 2D grid stored in row-major order, index as grid[y][x]
"""
from enum import Enum
import random
from actions import Actions

class CellValues(Enum):
    """The different values the cells can have."""
    EMPTY = "0"
    START = "S"
    END = "E"
    OBSTACLE = "X"

class CellState():
    """Representation for a cell state (coordinate and value).

    Attributes:
        x: column index (0-based)
        y: row index (0-based)
        state_value: scalar estimate V(s), currently unused in updates
    """
    x: int = 0
    y: int = 0
    
    # How much return is to be expected on average for this state/cell
    state_value: float = 0.0
    
    def __init__(self, x,y):
        self.x = x
        self.y = y
        self.state_value = 0.0

class CellActionProbs():
    """Action-value estimates Q(s,a) for a single cell state.

    Initialized with small random negative values and updated during training.
    """
    def __init__(self):
        # Action values (Q) for any given cell state
        # Initialized with small random values and will be adjusted during training.
        # Describes the average expected return per action for the given state.
        # IMPORTANT: keep this per-instance to avoid all cells sharing the same dict.
        self.action_values = {
            Actions.UP: random.uniform(-1.0, 0.0),
            Actions.DOWN: random.uniform(-1.0, 0.0),
            Actions.LEFT: random.uniform(-1.0, 0.0),
            Actions.RIGHT: random.uniform(-1.0, 0.0),
        }
    
    def get_action_values(self) -> dict[Actions, float]:
        """Returns the state-action-values for this cell."""
        return self.action_values
    def set_action_values(self, new_values: dict[Actions, float]):
        """Sets the action values."""
        self.action_values = new_values
        
    

class Cell():
    """A cell in the world."""
    def __init__(self, y, x, value = CellValues.EMPTY):
        self.state = CellState(x,y)
        self.value = value
        self.probs = CellActionProbs()
    def __repr__(self):
        return f"{self.value.value}"
    
    def get_props(self) -> CellActionProbs:
        """Get the state-action values."""
        return self.probs
    
    def get_state(self) -> CellState:
        """Get the state-representation"""
        return self.state
        

class Grid():
    """The world the agent acts in, as a 2D array of cells.

    Stored in row-major order so callers index as grid[y][x]. Height is the
    number of rows, width is the number of columns.
    """
    def __init__(self, height, width, default= CellValues.EMPTY):
        self.height = height
        self.width = width
        self._cells: list[list[Cell]] = []
        
        # Store cells in row-major order so callers can index as grid[y][x]
        for y in range(self.height):
            row: list[Cell] = []
            for x in range(self.width):
                # Create cell with coordinates (y, x) to keep CellState(x, y) correct
                row.append(Cell(y, x, CellValues.EMPTY))
            self._cells.append(row)
                
                
            
            
    
    def __getitem__(self, row):
        """Return the row (a list) so callers can do Grid[row][col]."""
        return self._cells[row]

    def __setitem__(self, row, value):
        """Allow assigning an entire row: Grid[row] = [...]"""
        self._cells[row] = value
    
    def __repr__(self):
        return f"Grid({self.height}x{self.width})"
    
    def visualize(self):
        """Return a simple string visualization of the grid values."""
        
        representation = "Grid:\n"
        for row in self._cells:
            representation += f"{row}\n"
        return representation
    
    def visualize_preferred_actions(self):
        """Return the grid with arrows for greedy actions per state."""
        representation = "Preferred Actions for Grid:\n"
        for row in self._cells:
            actions: list[str] = []
            for cell in row:
                if cell.value == CellValues.OBSTACLE:
                    actions.append("X")
                    continue
                if cell.value == CellValues.START:
                    actions.append("S")
                    continue
                if cell.value == CellValues.END:
                    actions.append("E")
                    continue
                
                props = cell.get_props().get_action_values()
                action = max(props, key=props.get)
                if action == Actions.UP:
                    actions.append("↑")
                elif action == Actions.DOWN:
                    actions.append("↓")
                elif action == Actions.RIGHT:
                    actions.append("→")
                elif action == Actions.LEFT:
                    actions.append("←")
                else:
                    actions.append("?")
            representation += f"{actions}\n"
        return representation
    

                
    