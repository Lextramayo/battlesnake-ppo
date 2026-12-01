# Welcome to
# __________         __    __  .__                               __
# \______   \_____ _/  |__/  |_|  |   ____   ______ ____ _____  |  | __ ____
#  |    |  _/\__  \\   __\   __\  | _/ __ \ /  ___//    \\__  \ |  |/ // __ \
#  |    |   \ / __ \|  |  |  | |  |_\  ___/ \___ \|   |  \/ __ \|    <\  ___/
#  |________/(______/__|  |__| |____/\_____>______>___|__(______/__|__\\_____>
#
# This file can be a nice home for your Battlesnake logic and helper functions.
#
# To get you started we've included code to prevent your Battlesnake from moving backwards.
# For more info see docs.battlesnake.com

import random
import typing
from collections import deque
import step_0_state_attributes as state_attributes

# info is called when you create your Battlesnake on play.battlesnake.com
# and controls your Battlesnake's appearance
# TIP: If you open your Battlesnake URL in a browser you should see this data
def info() -> typing.Dict:
    print("INFO")

    return {
        "apiversion": "1",
        "author": "Lexine",  # TODO: Your Battlesnake Username
        "color": "#FF0000",  # TODO: Choose color
        "head": "default",  # TODO: Choose head
        "tail": "default",  # TODO: Choose tail
    }


# start is called when your Battlesnake begins a game
def start(game_state: typing.Dict):
    print("GAME START")


# end is called when your Battlesnake finishes a game
def end(game_state: typing.Dict):
    print("GAME OVER\n")


HUNGRY_HEALTH = 40  # below this health, go for food
FULL_FRACTION = 0.5  # keep eating until the body fills this share of the board


# =========== v2 helpers: look further ahead than one move (Lecture 7 s1: BFS / flood fill) ==========
def _flood_fill(start, blocked, width, height):
    """All cells reachable from start without crossing blocked cells (breadth-first search)."""
    seen, queue = {start}, deque([start])
    while queue:
        x, y = queue.popleft()
        for dx, dy in ((0, 1), (0, -1), (-1, 0), (1, 0)):
            cell = (x + dx, y + dy)
            if 0 <= cell[0] < width and 0 <= cell[1] < height and cell not in blocked and cell not in seen:
                seen.add(cell)
                queue.append(cell)
    return seen


def _bfs_distance(start, targets, blocked, width, height):
    """Shortest path length from start to the nearest target, or None if none is reachable."""
    if start in targets:
        return 0
    seen, queue = {start}, deque([(start, 0)])
    while queue:
        (x, y), dist = queue.popleft()
        for dx, dy in ((0, 1), (0, -1), (-1, 0), (1, 0)):
            cell = (x + dx, y + dy)
            if 0 <= cell[0] < width and 0 <= cell[1] < height and cell not in blocked and cell not in seen:
                if cell in targets:
                    return dist + 1
                seen.add(cell)
                queue.append((cell, dist + 1))
    return None


def _evaluate_move(game_state, next_pos):
    """Simulate one step and return (free space after the move, can we still reach our tail?)."""
    board, you = game_state["board"], game_state["you"]
    width, height = board["width"], board["height"]
    body = [(p["x"], p["y"]) for p in you["body"]]
    food = {(f["x"], f["y"]) for f in board["food"]}
    eats = next_pos in food
    # After the move the head is at next_pos; the tail moves away unless we eat (then we grow).
    new_body = [next_pos] + (body if eats else body[:-1])
    blocked = set(new_body[1:-1])  # our own tail cell will be free by the time we get there
    for snake in board["snakes"]:
        if snake["id"] != you["id"]:
            blocked |= {(p["x"], p["y"]) for p in snake["body"][:-1]}
    space = _flood_fill(next_pos, blocked, width, height)
    tail = new_body[-1]
    tail_reachable = tail in space and tail != next_pos and len(new_body) > 2 and tail != new_body[-2]
    return len(space), tail_reachable


def _risky_head_to_head(game_state, next_pos):
    """True if an opponent at least as long as us could also move into next_pos (we would lose)."""
    you = game_state["you"]
    for snake in game_state["board"]["snakes"]:
        if snake["id"] == you["id"] or snake["length"] < you["length"]:
            continue
        hx, hy = snake["body"][0]["x"], snake["body"][0]["y"]
        if abs(hx - next_pos[0]) + abs(hy - next_pos[1]) == 1:
            return True
    return False


# move is called on every turn and returns your next move
# Valid moves are "up", "down", "left", or "right"
# See https://docs.battlesnake.com/api/example-move for available data
def move(game_state: typing.Dict) -> typing.Dict:
    # v2 rule bot. v1 chased the nearest apple among one-step-safe moves and often followed
    # food into pockets it could not leave. v2 keeps the same one-step safety check, then:
    #   1. drops moves into a pocket smaller than our body, unless we can still reach our tail
    #   2. avoids head-to-head squares next to an opponent that is at least as long
    #   3. heads for the nearest apple by real path length (BFS), not Manhattan distance
    #   4. with no reachable apple, takes the move with the most free space (tail-following).
    is_move_safe, next_positions = state_attributes.move_safety(game_state)
    # v3: move_safety treats our own tail as a wall, but the tail moves away next turn unless it is
    # stacked (we just ate). Stepping onto it is safe then, and tail-following needs it.
    body = game_state["you"]["body"]
    tail = (body[-1]["x"], body[-1]["y"])
    tail_will_move = len(body) > 2 and (body[-2]["x"], body[-2]["y"]) != tail
    others = {(p["x"], p["y"]) for s in game_state["board"]["snakes"]
              if s["id"] != game_state["you"]["id"] for p in s["body"]}
    for m, pos in next_positions.items():
        if pos == tail and tail_will_move and pos not in others:
            is_move_safe[m] = True
    safe_moves = [m for m, ok in is_move_safe.items() if ok]

    if not safe_moves:
        # Nothing is safe this turn: pick any move that stays on the board (an opponent's tail may move).
        board = game_state["board"]
        on_board = [m for m, (x, y) in next_positions.items()
                    if 0 <= x < board["width"] and 0 <= y < board["height"]]
        next_move = random.choice(on_board or ["up"])
        print(f"MOVE {game_state['turn']}: No safe moves detected! Moving {next_move}")
        return {"move": next_move}

    length = game_state["you"]["length"]
    info_by_move = {m: _evaluate_move(game_state, next_positions[m]) for m in safe_moves}

    # 1. Moves that leave enough room for our body, or keep a path to our tail.
    roomy = [m for m in safe_moves if info_by_move[m][0] >= length or info_by_move[m][1]]
    candidates = roomy or sorted(safe_moves, key=lambda m: -info_by_move[m][0])[:1]

    # 2. Prefer squares an equal-or-longer opponent cannot also step into.
    no_clash = [m for m in candidates if not _risky_head_to_head(game_state, next_positions[m])]
    candidates = no_clash or candidates

    # 3. Only go for food when we need it (Lecture 5 s2: greedy reward can backfire).
    #    Every apple makes the snake longer and the board tighter, so a long, healthy snake
    #    should keep space open instead. Hungry = low health, or shorter than an opponent.
    board = game_state["board"]
    you = game_state["you"]
    longest_opponent = max((s["length"] for s in board["snakes"] if s["id"] != you["id"]), default=0)
    hungry = you["health"] < HUNGRY_HEALTH or you["length"] <= longest_opponent or you["length"] < FULL_FRACTION * board["width"] * board["height"]

    if hungry:
        # Nearest apple by path length; ties broken by more free space.
        food = {(f["x"], f["y"]) for f in board["food"]}
        blocked = {(p["x"], p["y"]) for s in board["snakes"] for p in s["body"][:-1]}
        best_move, best_key = None, None
        for m in candidates:
            dist = _bfs_distance(next_positions[m], food, blocked, board["width"], board["height"]) if food else None
            key = (dist is None, dist if dist is not None else 0, -info_by_move[m][0])
            if best_key is None or key < best_key:
                best_move, best_key = m, key
        next_move = best_move
    else:
        # 4. Not hungry: follow the tail (keeps the body coiled and the board open), avoid eating.
        food = {(f["x"], f["y"]) for f in board["food"]}
        tail = (you["body"][-1]["x"], you["body"][-1]["y"])
        def calm_key(m):
            x, y = next_positions[m]
            return (next_positions[m] in food,                    # don't eat if we don't need to
                    not info_by_move[m][1],                        # keep a path to the tail
                    abs(x - tail[0]) + abs(y - tail[1]),           # stay close to the tail
                    -info_by_move[m][0])                           # then most free space
        next_move = min(candidates, key=calm_key)
    print(f"MOVE {game_state['turn']}: {next_move}")
    return {"move": next_move}


# Start server when `python main.py` is run
if __name__ == "__main__":
    from server import run_server

    run_server({"info": info, "start": start, "move": move, "end": end})