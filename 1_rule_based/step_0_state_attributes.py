"""Shared Battlesnake attributes and training examples, independent of any agent.

Edit state_to_attributes() to select recorded features and INPUT_COLUMNS to
select numeric network inputs. Recording, training and live inference all use
this schema. Other agents can import these helpers without importing a bot or
starting the simulator.
"""
import copy
from collections import deque
from pathlib import Path

import pandas as pd


ACTIONS = ["up", "down", "left", "right"]
DELTAS = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}
MAX_BOARD_WIDTH = 11
MAX_BOARD_HEIGHT = 11
MAX_FOOD = 8
MAX_OPPONENTS = 4

# These numeric columns are the network's inputs. The complete apple list and
# original state are also recorded, but variable-length lists are not MLP inputs.
INPUT_COLUMNS = [
    "board_width", "board_height", "turn", "health", "length",
    "head_x", "head_y",
    *[f"direction_{action}" for action in ACTIONS],
    *[f"safe_{action}" for action in ACTIONS],
    *[f"food_{index}_{axis}" for index in range(MAX_FOOD) for axis in ("x", "y", "dx", "dy")],
    *[f"opponent_{index}_{name}" for index in range(MAX_OPPONENTS)
      for name in ("present", "health", "length", "head_x", "head_y", "dx", "dy")],
    *[f"food_cell_{x}_{y}" for y in range(MAX_BOARD_HEIGHT) for x in range(MAX_BOARD_WIDTH)],
    *[f"blocked_cell_{x}_{y}" for y in range(MAX_BOARD_HEIGHT) for x in range(MAX_BOARD_WIDTH)],
    *[f"reachable_cell_{x}_{y}" for y in range(MAX_BOARD_HEIGHT) for x in range(MAX_BOARD_WIDTH)],
]


def _inside(x, y, width, height):
    return 0 <= x < width and 0 <= y < height


def _grid_attributes(prefix, cells):
    return {
        f"{prefix}_{x}_{y}": int((x, y) in cells)
        for y in range(MAX_BOARD_HEIGHT)
        for x in range(MAX_BOARD_WIDTH)
    }


def move_safety(game_state):
    is_move_safe = {"up": True, "down": True, "left": True, "right": True}

    # We've included code to prevent your Battlesnake from moving backwards
    my_head = game_state["you"]["body"][0]  # Coordinates of your head
    my_neck = game_state["you"]["body"][1]  # Coordinates of your "neck"

    if my_neck["x"] < my_head["x"]:  # Neck is left of head, don't move left
        is_move_safe["left"] = False
    elif my_neck["x"] > my_head["x"]:  # Neck is right of head, don't move right
        is_move_safe["right"] = False
    elif my_neck["y"] < my_head["y"]:  # Neck is below head, don't move down
        is_move_safe["down"] = False
    elif my_neck["y"] > my_head["y"]:  # Neck is above head, don't move up
        is_move_safe["up"] = False

    # =========== TODO: Step 1 - Prevent your Battlesnake from moving out of bounds =========================================================
    board_width = game_state["board"]["width"]
    board_height = game_state["board"]["height"]

    if my_head["x"] == 0:                   # If head is at the left edge (first index), don't move left
        is_move_safe["left"] = False
    if my_head["x"] == board_width - 1:     # If head is at the right edge (last index), don't move right
        is_move_safe["right"] = False
    if my_head["y"] == 0:                   # If head is at the bottom edge (first index), don't move down
        is_move_safe["down"] = False
    if my_head["y"] == board_height - 1:    # If head is at the top edge (last index), don't move up
        is_move_safe["up"] = False

    # =========== TODO: Step 2 - Prevent your Battlesnake from colliding with itself ====================================================
    my_body = game_state['you']['body']
    # Gather all the coords of body (index 1 and beyond) except the head (index 0) 
    body_positions = {(segment["x"], segment["y"]) for segment in my_body[1:]} # stores coords as (x, y)

    # Define target coordinates for each directional step
    next_positions = {
        "up": (my_head["x"], my_head["y"] + 1),     # same column, one row up
        "down": (my_head["x"], my_head["y"] - 1),   # same column, one row down
        "left": (my_head["x"] - 1, my_head["y"]),   # one column left, same row
        "right": (my_head["x"] + 1, my_head["y"]),  # one column right, same row
    }

    # Block directions that hit your own body
    for direction, position in next_positions.items():
        if position in body_positions:
            is_move_safe[direction] = False

    # =========== TODO: Step 3 - Prevent your Battlesnake from colliding with other Battlesnakes =================================================
    opponents = game_state['board']['snakes']

    # Gather opponent body segments into a separate coordinate set
    opponent_positions = {(segment["x"], segment["y"]) 
                          for snake in opponents 
                          for segment in snake['body']
                          if snake['id'] != game_state['you']['id']}  # Exclude your own snake
            
    # Block directions that hit an opponent's body
    for direction, position in next_positions.items():
        if position in opponent_positions:
            is_move_safe[direction] = False

    return is_move_safe, next_positions

def _reachable_cells(head, blocked, width, height):
    """Return tiles reachable from the head without crossing occupied cells."""
    start = (head["x"], head["y"])
    reachable = {start}
    queue = deque([start])
    while queue:
        x, y = queue.popleft()
        for dx, dy in DELTAS.values():
            tile = (x + dx, y + dy)
            if (_inside(*tile, width, height) and tile not in blocked
                    and tile not in reachable):
                reachable.add(tile)
                queue.append(tile)
    return reachable


def state_to_attributes(state):
    """OPTIONAL TASK: add attributes here; add numeric inputs to INPUT_COLUMNS.

    Step 3 calls this exact function during live play. Safe means inside the
    board and outside all current body cells. Tails are treated as occupied.
    This does not predict future traps or simultaneous head-to-head collisions.
    """
    board, snake = state["board"], state["you"]

    # TODO: add further attributes you want to track. For each attribute, also add the
    # name of the attribute in the list called INPUT_COLUMNS above.


    # The fixed-size encoding below includes board dimensions, turn, health, direction,
    # safe moves, food, opponents, blocked cells, and reachable tiles.
    width, height = board["width"], board["height"]
    head = snake["body"][0]
    body_cells = {(part["x"], part["y"]) for part in snake["body"]}
    opponent_snakes = [other for other in board.get("snakes", []) if other["id"] != snake["id"]]
    opponent_cells = {
        (part["x"], part["y"])
        for other in opponent_snakes
        for part in other["body"]
    }
    blocked = body_cells | opponent_cells
    reachable = _reachable_cells(head, blocked - {tuple(head.values())}, width, height)

    direction = {action: 0 for action in ACTIONS}
    if len(snake["body"]) > 1:
        neck = snake["body"][1]
        delta = (head["x"] - neck["x"], head["y"] - neck["y"])
        for action, action_delta in DELTAS.items():
            direction[action] = int(delta == action_delta)

    safe, _ = move_safety(state)
    safe = {action: int(is_safe) for action, is_safe in safe.items()}

    attributes = {
        "board_width": width,
        "board_height": height,
        "turn": state["turn"],
        "health": snake["health"],
        "length": snake["length"],
        "head_x": head["x"],
        "head_y": head["y"],
        **{f"direction_{action}": value for action, value in direction.items()},
        **{f"safe_{action}": value for action, value in safe.items()},
    }

    for index in range(MAX_FOOD):
        food = board.get("food", [])[index] if index < len(board.get("food", [])) else {}
        attributes.update({
            f"food_{index}_x": food.get("x", -1),
            f"food_{index}_y": food.get("y", -1),
            f"food_{index}_dx": food.get("x", -1) - head["x"] if food else 0,
            f"food_{index}_dy": food.get("y", -1) - head["y"] if food else 0,
        })

    for index in range(MAX_OPPONENTS):
        opponent = opponent_snakes[index] if index < len(opponent_snakes) else None
        opponent_head = opponent["body"][0] if opponent else {}
        attributes.update({
            f"opponent_{index}_present": int(opponent is not None),
            f"opponent_{index}_health": opponent.get("health", 0) if opponent else 0,
            f"opponent_{index}_length": opponent.get("length", 0) if opponent else 0,
            f"opponent_{index}_head_x": opponent_head.get("x", -1),
            f"opponent_{index}_head_y": opponent_head.get("y", -1),
            f"opponent_{index}_dx": opponent_head.get("x", -1) - head["x"] if opponent else 0,
            f"opponent_{index}_dy": opponent_head.get("y", -1) - head["y"] if opponent else 0,
        })

    attributes.update(_grid_attributes("food_cell", {
        (food["x"], food["y"]) for food in board.get("food", [])
    }))
    attributes.update(_grid_attributes("blocked_cell", blocked))
    attributes.update(_grid_attributes("reachable_cell", reachable))

    # TODO: add the following two code lines at the bottom of the action selection
    # function of your rule-based agent right before it returns the next_move of your snake.
    # ```
    #      if recording_enabled:
    #          record_state(game_state, next_move)
    # ```
    # This will ensure that the following files work as expected.

    return attributes


def make_training_example(game_state, direction, *, label_source, seed=None):
    """Build an independent state/action snapshot for any agent's dataset.

    The caller owns the rows and decides when to store them. For example:
    rows.append(make_training_example(state, direction, label_source="my_agent"))
    """
    row = {
        **state_to_attributes(game_state),
        "game_id": game_state["game"]["id"],
        "turn": game_state["turn"],
        "seed": seed,
        "direction": direction,
        "label_source": label_source,
        "state": game_state,
    }
    return copy.deepcopy(row)


def load_dataframe(path):
    """Restore the saved pandas DataFrame, including its nested apple lists."""
    df = pd.read_json(Path(path), orient="table")
    required = set(INPUT_COLUMNS + ["game_id", "turn", "direction", "state"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}. Record a new dataset after changing attributes.")
    if df.empty:
        raise ValueError("The DataFrame is empty. Record some agent decisions in Step 1 first.")
    if not df["direction"].isin(ACTIONS).all():
        raise ValueError("Every label must be up, down, left or right.")
    if df.duplicated(["game_id", "turn"]).any():
        raise ValueError("The dataset contains duplicate game/turn pairs.")
    return df
