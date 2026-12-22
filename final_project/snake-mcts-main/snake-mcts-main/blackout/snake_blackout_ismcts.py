"""
Root-Determinized Information-Set MCTS (ISMCTS) for Battlesnake Blackout.

Parameters (env vars or defaults below):
    ISMCTS_DETERMINIZATIONS=8              # K in {4, 8, 16}
    ISMCTS_EXPLORATION_C=1.414             # UCB1 exploration constant C
    TOTAL_MOVE_TIME_BUDGET_SECONDS=0.25    # Wall-clock search budget (< 0.50s)
    MAX_ITERATIONS_PER_DETERMINIZATION=0   # 0 = time-budgeted; >0 = fixed cap per K
    ROLLOUT_HORIZON_STEPS=10               # Playout depth H
    LOG_TO_CSV=1                           # 1 = write timestamped CSV log on /end
    LOG_DIR=logs                           # Output folder for CSV logs
"""

import csv
import logging
import math
import os
import random
import sys
import time
from collections import deque
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union

from flask import Flask, request
from pydantic import BaseModel

# CHANGE [ISMCTS]: Tunable parameters & CSV log settings
DEFAULT_NUM_DETERMINIZATIONS = int(os.environ.get("ISMCTS_DETERMINIZATIONS", "8"))
DEFAULT_EXPLORATION_C = float(os.environ.get("ISMCTS_EXPLORATION_C", str(math.sqrt(2.0))))
DEFAULT_TOTAL_MOVE_TIME_BUDGET_SECONDS = float(
    os.environ.get("TOTAL_MOVE_TIME_BUDGET_SECONDS", "0.25")
)
DEFAULT_MAX_ITERATIONS_PER_DETERMINIZATION = int(
    os.environ.get("MAX_ITERATIONS_PER_DETERMINIZATION", "0")
)
DEFAULT_ROLLOUT_HORIZON_STEPS = int(os.environ.get("ROLLOUT_HORIZON_STEPS", "10"))
DEFAULT_LOG_TO_CSV = os.environ.get("LOG_TO_CSV", "1").strip() == "1"
DEFAULT_LOG_DIR = Path(
    os.environ.get("LOG_DIR", str(Path(__file__).parent.parent.resolve() / "logs"))
)


class BlackoutBoardCoordinate(BaseModel):
    x: int
    y: int


class BlackoutFoodCoordinate(BlackoutBoardCoordinate):
    spawn_turn: int


class BlackoutEliminationCause(str, Enum):
    ELIMINATED_BY_COLLISION = "snake-collision"
    ELIMINATED_BY_SELF_COLLISION = "snake-self-collision"
    ELIMINATED_BY_OUT_OF_HEALTH = "out-of-health"
    ELIMINATED_BY_HEAD_TO_HEAD_COLLISION = "head-collision"
    ELIMINATED_BY_OUT_OF_BOUNDS = "wall-collision"


class BlackoutEliminationEvent(BaseModel):
    cause: BlackoutEliminationCause
    turn: int
    by: Optional[str] = None


class BlackoutSnakeCustomizations(BaseModel):
    color: Union[Tuple[int, int, int], List[int]]
    head: Optional[str] = "default"
    tail: Optional[str] = "default"


class BlackoutSnakeState(BaseModel):
    id: str
    name: str
    length: int
    latency: Optional[str] = "0"
    squad: Optional[str] = None
    shout: Optional[str] = ""
    health: Optional[int] = 0
    head: Optional[BlackoutBoardCoordinate] = None
    body: List[Optional[BlackoutBoardCoordinate]]
    customizations: BlackoutSnakeCustomizations
    elimination_event: Optional[BlackoutEliminationEvent] = None


class BlackoutRoyaleSettings(BaseModel):
    shrinkEveryNTurns: int


class BlackoutSquadSettings(BaseModel):
    allowBodyCollisions: bool
    sharedElimination: bool
    sharedHealth: bool
    sharedLength: bool


class BlackoutRulesetSettings(BaseModel):
    foodSpawnChance: int
    hazardDamagePerTurn: int
    minimumFood: int
    viewRadius: Optional[int] = 5
    royale: BlackoutRoyaleSettings
    squad: BlackoutSquadSettings


class BlackoutRuleset(BaseModel):
    name: str
    version: str
    settings: BlackoutRulesetSettings


class BlackoutGameMetadata(BaseModel):
    id: str
    map: Optional[str] = "standard"
    source: str
    timeout: int
    ruleset: BlackoutRuleset


class BlackoutBoardState(BaseModel):
    height: int
    width: int
    food: List[BlackoutFoodCoordinate]
    hazards: List[BlackoutBoardCoordinate]
    snakes: List[BlackoutSnakeState]


class BlackoutGameState(BaseModel):
    turn: int
    game: BlackoutGameMetadata
    board: BlackoutBoardState
    you: BlackoutSnakeState


class CardinalDirection(str, Enum):
    UP = "up"
    RIGHT = "right"
    DOWN = "down"
    LEFT = "left"

    @property
    def coordinate_delta(self) -> Tuple[int, int]:
        if self is CardinalDirection.DOWN:
            return 0, -1
        if self is CardinalDirection.UP:
            return 0, 1
        if self is CardinalDirection.LEFT:
            return -1, 0
        return 1, 0

    @property
    def delta_x(self) -> int:
        return self.coordinate_delta[0]

    @property
    def delta_y(self) -> int:
        return self.coordinate_delta[1]


class BlackoutMoveDecision(BaseModel):
    move: CardinalDirection


def is_coordinate_visible_and_on_board(
    coordinate: Optional[BlackoutBoardCoordinate],
    board_width: int,
    board_height: int,
) -> bool:
    if coordinate is None:
        return False
    return 0 <= coordinate.x < board_width and 0 <= coordinate.y < board_height


def calculate_manhattan_distance(
    first_coordinate: BlackoutBoardCoordinate,
    second_coordinate: BlackoutBoardCoordinate,
) -> int:
    return abs(first_coordinate.x - second_coordinate.x) + abs(
        first_coordinate.y - second_coordinate.y
    )


def collect_in_bounds_neighbor_moves(
    origin_coordinate: BlackoutBoardCoordinate,
    board_width: int,
    board_height: int,
) -> List[Tuple[BlackoutBoardCoordinate, CardinalDirection]]:
    in_bounds_neighbor_moves: List[Tuple[BlackoutBoardCoordinate, CardinalDirection]] = []
    for candidate_direction in CardinalDirection:
        neighbor_x = origin_coordinate.x + candidate_direction.delta_x
        neighbor_y = origin_coordinate.y + candidate_direction.delta_y
        if 0 <= neighbor_x < board_width and 0 <= neighbor_y < board_height:
            in_bounds_neighbor_moves.append(
                (BlackoutBoardCoordinate(x=neighbor_x, y=neighbor_y), candidate_direction)
            )
    return in_bounds_neighbor_moves


def extract_occupied_obstacle_coordinates_partial_observability(
    blackout_game_state: BlackoutGameState,
) -> Set[Tuple[int, int]]:
    occupied_obstacle_coordinates: Set[Tuple[int, int]] = set()
    board_width = blackout_game_state.board.width
    board_height = blackout_game_state.board.height
    own_snake_identifier = blackout_game_state.you.id

    for snake_state in blackout_game_state.board.snakes:
        visible_body_segments = [
            segment_coordinate
            for segment_coordinate in snake_state.body
            if is_coordinate_visible_and_on_board(segment_coordinate, board_width, board_height)
        ]
        if not visible_body_segments:
            continue

        if snake_state.id == own_snake_identifier:
            for segment_coordinate in visible_body_segments[:-1]:
                occupied_obstacle_coordinates.add(
                    (segment_coordinate.x, segment_coordinate.y)
                )
            own_snake_just_ate_or_is_short = (
                blackout_game_state.you.health == 100 or len(visible_body_segments) <= 2
            )
            if own_snake_just_ate_or_is_short:
                own_tail_coordinate = visible_body_segments[-1]
                occupied_obstacle_coordinates.add(
                    (own_tail_coordinate.x, own_tail_coordinate.y)
                )
        else:
            for segment_coordinate in visible_body_segments:
                occupied_obstacle_coordinates.add(
                    (segment_coordinate.x, segment_coordinate.y)
                )

    return occupied_obstacle_coordinates


def identify_lethal_visible_opponent_head_danger_coordinates(
    blackout_game_state: BlackoutGameState,
) -> Set[Tuple[int, int]]:
    lethal_head_danger_coordinates: Set[Tuple[int, int]] = set()
    own_snake_length = blackout_game_state.you.length
    own_snake_identifier = blackout_game_state.you.id
    board_width = blackout_game_state.board.width
    board_height = blackout_game_state.board.height

    for snake_state in blackout_game_state.board.snakes:
        if snake_state.id == own_snake_identifier:
            continue
        if not is_coordinate_visible_and_on_board(snake_state.head, board_width, board_height):
            continue
        if snake_state.head is not None and snake_state.length >= own_snake_length:
            for neighbor_coordinate, _ in collect_in_bounds_neighbor_moves(
                snake_state.head,
                board_width,
                board_height,
            ):
                lethal_head_danger_coordinates.add(
                    (neighbor_coordinate.x, neighbor_coordinate.y)
                )

    return lethal_head_danger_coordinates


def count_reachable_cells_via_flood_fill(
    starting_coordinate: BlackoutBoardCoordinate,
    obstacle_coordinates: Set[Tuple[int, int]],
    board_width: int,
    board_height: int,
    maximum_cells_to_explore: int = 250,
) -> int:
    starting_coordinate_tuple = (starting_coordinate.x, starting_coordinate.y)
    if starting_coordinate_tuple in obstacle_coordinates:
        return 0

    visited_coordinates: Set[Tuple[int, int]] = {starting_coordinate_tuple}
    breadth_first_queue: deque[BlackoutBoardCoordinate] = deque([starting_coordinate])
    reachable_cell_count = 0

    while breadth_first_queue and reachable_cell_count < maximum_cells_to_explore:
        current_coordinate = breadth_first_queue.popleft()
        reachable_cell_count += 1

        for neighbor_coordinate, _ in collect_in_bounds_neighbor_moves(
            current_coordinate,
            board_width,
            board_height,
        ):
            neighbor_coordinate_tuple = (neighbor_coordinate.x, neighbor_coordinate.y)
            if (
                neighbor_coordinate_tuple not in visited_coordinates
                and neighbor_coordinate_tuple not in obstacle_coordinates
            ):
                visited_coordinates.add(neighbor_coordinate_tuple)
                breadth_first_queue.append(neighbor_coordinate)

    return reachable_cell_count


# CHANGE [ISMCTS]: Lightweight shared UCT node & root determinization sampler
class _ISMCTSNode:
    __slots__ = ("move", "parent", "visits", "avails", "reward", "children")

    def __init__(
        self,
        move: Optional[CardinalDirection] = None,
        parent: Optional["_ISMCTSNode"] = None,
    ):
        self.move = move
        self.parent = parent
        self.visits = 0
        self.avails = 1
        self.reward = 0.0
        self.children: Dict[CardinalDirection, "_ISMCTSNode"] = {}


def sample_determinized_obstacle_sets(
    blackout_game_state: BlackoutGameState,
    base_obstacles: Set[Tuple[int, int]],
    num_determinizations: int,
) -> List[Set[Tuple[int, int]]]:
    """Place each alive occluded opponent into valid unobserved cells outside viewRadius."""
    width = blackout_game_state.board.width
    height = blackout_game_state.board.height
    own_head = blackout_game_state.you.head
    own_id = blackout_game_state.you.id
    view_radius = blackout_game_state.game.ruleset.settings.viewRadius or 5
    assert own_head is not None

    occluded_opponents = [
        s
        for s in blackout_game_state.board.snakes
        if s.id != own_id
        and s.elimination_event is None
        and not is_coordinate_visible_and_on_board(s.head, width, height)
    ]
    unobserved = [
        (x, y)
        for x in range(width)
        for y in range(height)
        if abs(x - own_head.x) + abs(y - own_head.y) > view_radius and (x, y) not in base_obstacles
    ]
    unobserved_set = set(unobserved)

    determinizations: List[Set[Tuple[int, int]]] = []
    for _ in range(max(1, num_determinizations)):
        sampled = set(base_obstacles)
        for opp in occluded_opponents:
            free = [c for c in unobserved if c not in sampled]
            if not free:
                break
            cell = random.choice(free)
            sampled.add(cell)
            for _seg in range(max(0, max(opp.length, 3) - 1)):
                adj = [
                    (cell[0] + d.delta_x, cell[1] + d.delta_y)
                    for d in CardinalDirection
                    if (cell[0] + d.delta_x, cell[1] + d.delta_y) in unobserved_set
                    and (cell[0] + d.delta_x, cell[1] + d.delta_y) not in sampled
                ]
                if not adj:
                    break
                cell = random.choice(adj)
                sampled.add(cell)
        determinizations.append(sampled)
    return determinizations


def append_csv_row(csv_path: Path, headers: List[str], row: List[object]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if write_header:
            writer.writerow(headers)
        writer.writerow(row)


class BlackoutMonteCarloTreeSearchAgent:
    def __init__(
        self,
        total_move_time_budget_seconds: float = DEFAULT_TOTAL_MOVE_TIME_BUDGET_SECONDS,
        minimum_time_remaining_for_rollouts_seconds: float = 0.05,
        rollout_budget_per_candidate_seconds: float = 0.040,
        rollout_horizon_steps: int = DEFAULT_ROLLOUT_HORIZON_STEPS,
        maximum_candidate_branches_for_rollout: int = 3,
        num_determinizations: int = DEFAULT_NUM_DETERMINIZATIONS,
        exploration_constant: float = DEFAULT_EXPLORATION_C,
        max_iterations_per_determinization: int = DEFAULT_MAX_ITERATIONS_PER_DETERMINIZATION,
        log_to_csv: bool = DEFAULT_LOG_TO_CSV,
        log_dir: Path = DEFAULT_LOG_DIR,
    ):
        self.total_move_time_budget_seconds = total_move_time_budget_seconds
        self.minimum_time_remaining_for_rollouts_seconds = (
            minimum_time_remaining_for_rollouts_seconds
        )
        self.rollout_budget_per_candidate_seconds = rollout_budget_per_candidate_seconds
        self.rollout_horizon_steps = rollout_horizon_steps
        self.maximum_candidate_branches_for_rollout = maximum_candidate_branches_for_rollout
        self.persistent_food_coordinates_by_game_id: Dict[str, Set[Tuple[int, int]]] = {}
        # CHANGE [ISMCTS]: ISMCTS parameters + per-session CSV log file
        self.num_determinizations = num_determinizations
        self.exploration_constant = exploration_constant
        self.max_iterations_per_determinization = max_iterations_per_determinization
        self.log_to_csv = log_to_csv
        session_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_log_path = log_dir / f"blackout_ismcts_k{self.num_determinizations}_{session_ts}.csv"
        self._game_metrics: Dict[str, Dict[str, List[float]]] = {}

    def get_agent_info_payload(self, include_name: bool = False) -> Dict[str, str]:
        agent_info_payload: Dict[str, str] = {
            "apiversion": "1",
            "author": "BattlesnakeResearch",
            "color": "#00BFFF",
            "head": "default",
            "tail": "default",
        }
        if include_name:
            agent_info_payload["name"] = f"Blackout ISMCTS (K={self.num_determinizations}, C={self.exploration_constant})"
        return agent_info_payload

    def handle_game_start(self, blackout_game_state: BlackoutGameState) -> None:
        game_id = blackout_game_state.game.id
        self.persistent_food_coordinates_by_game_id[game_id] = set()
        self._game_metrics[game_id] = {"det_ms": [], "iters": [], "depth": [], "move_ms": []}

    def handle_game_end(self, blackout_game_state: BlackoutGameState) -> None:
        game_id = blackout_game_state.game.id
        metrics = self._game_metrics.pop(game_id, None)
        if self.log_to_csv and metrics and metrics["move_ms"]:
            turns = len(metrics["move_ms"])
            elim = (
                blackout_game_state.you.elimination_event.cause.value
                if blackout_game_state.you.elimination_event is not None
                else "alive"
            )
            timeouts = sum(1 for ms in metrics["move_ms"] if ms > 500.0)
            append_csv_row(
                self.csv_log_path,
                [
                    "timestamp",
                    "game_id",
                    "turns",
                    "final_length",
                    "final_health",
                    "elimination_cause",
                    "num_determinizations",
                    "exploration_c",
                    "horizon_steps",
                    "time_budget_s",
                    "max_iters_per_det",
                    "avg_det_overhead_ms",
                    "avg_iterations_per_turn",
                    "avg_max_tree_depth",
                    "avg_move_ms",
                    "max_move_ms",
                    "timeouts_over_500ms",
                ],
                [
                    datetime.now().isoformat(timespec="seconds"),
                    game_id,
                    turns,
                    blackout_game_state.you.length,
                    blackout_game_state.you.health if blackout_game_state.you.health is not None else 0,
                    elim,
                    self.num_determinizations,
                    round(self.exploration_constant, 4),
                    self.rollout_horizon_steps,
                    self.total_move_time_budget_seconds,
                    self.max_iterations_per_determinization,
                    round(sum(metrics["det_ms"]) / turns, 3),
                    round(sum(metrics["iters"]) / turns, 2),
                    round(sum(metrics["depth"]) / turns, 2),
                    round(sum(metrics["move_ms"]) / turns, 3),
                    round(max(metrics["move_ms"]), 3),
                    timeouts,
                ],
            )
            print(f"[ISMCTS] Logged game {game_id} -> {self.csv_log_path}")
        if game_id in self.persistent_food_coordinates_by_game_id:
            del self.persistent_food_coordinates_by_game_id[game_id]

    def synchronize_persistent_food_memory(
        self,
        blackout_game_state: BlackoutGameState,
    ) -> Set[Tuple[int, int]]:
        game_identifier = blackout_game_state.game.id
        if game_identifier not in self.persistent_food_coordinates_by_game_id:
            self.persistent_food_coordinates_by_game_id[game_identifier] = set()

        remembered_food_coordinates = self.persistent_food_coordinates_by_game_id[game_identifier]
        currently_visible_food_coordinates: Set[Tuple[int, int]] = set()
        for visible_food_item in blackout_game_state.board.food:
            visible_food_tuple = (visible_food_item.x, visible_food_item.y)
            remembered_food_coordinates.add(visible_food_tuple)
            currently_visible_food_coordinates.add(visible_food_tuple)

        own_head_coordinate = blackout_game_state.you.head
        if own_head_coordinate is None:
            return remembered_food_coordinates

        configured_view_radius = blackout_game_state.game.ruleset.settings.viewRadius or 5
        consumed_or_expired_food_coordinates: Set[Tuple[int, int]] = set()

        for food_x, food_y in remembered_food_coordinates:
            manhattan_distance_from_head = abs(food_x - own_head_coordinate.x) + abs(
                food_y - own_head_coordinate.y
            )
            if (
                manhattan_distance_from_head <= configured_view_radius
                and (food_x, food_y) not in currently_visible_food_coordinates
            ):
                consumed_or_expired_food_coordinates.add((food_x, food_y))

        updated_food_coordinates = (
            remembered_food_coordinates - consumed_or_expired_food_coordinates
        )
        self.persistent_food_coordinates_by_game_id[game_identifier] = updated_food_coordinates
        return updated_food_coordinates

    def select_move(self, blackout_game_state: BlackoutGameState) -> BlackoutMoveDecision:
        move_selection_started_timestamp = time.perf_counter()

        known_food_coordinates = self.synchronize_persistent_food_memory(blackout_game_state)
        own_head_coordinate = blackout_game_state.you.head
        assert own_head_coordinate is not None

        board_width = blackout_game_state.board.width
        board_height = blackout_game_state.board.height
        occupied_obstacle_coordinates = (
            extract_occupied_obstacle_coordinates_partial_observability(blackout_game_state)
        )
        lethal_head_danger_coordinates = (
            identify_lethal_visible_opponent_head_danger_coordinates(blackout_game_state)
        )

        all_in_bounds_moves = collect_in_bounds_neighbor_moves(
            own_head_coordinate,
            board_width,
            board_height,
        )
        non_colliding_candidate_moves: List[
            Tuple[BlackoutBoardCoordinate, CardinalDirection]
        ] = []
        for candidate_coordinate, candidate_direction in all_in_bounds_moves:
            candidate_coordinate_tuple = (candidate_coordinate.x, candidate_coordinate.y)
            if candidate_coordinate_tuple not in occupied_obstacle_coordinates:
                non_colliding_candidate_moves.append(
                    (candidate_coordinate, candidate_direction)
                )

        if not non_colliding_candidate_moves:
            return BlackoutMoveDecision(move=CardinalDirection.UP)

        scored_candidate_moves: List[Tuple[float, CardinalDirection]] = []
        own_snake_length = blackout_game_state.you.length
        own_snake_health = (
            blackout_game_state.you.health
            if blackout_game_state.you.health is not None
            else 100
        )
        board_center_x = board_width // 2
        board_center_y = board_height // 2

        for candidate_coordinate, candidate_direction in non_colliding_candidate_moves:
            candidate_coordinate_tuple = (candidate_coordinate.x, candidate_coordinate.y)
            heuristic_evaluation_score = 0.0

            if candidate_coordinate_tuple in lethal_head_danger_coordinates:
                heuristic_evaluation_score -= 500.0
            else:
                heuristic_evaluation_score += 50.0

            reachable_space_cell_count = count_reachable_cells_via_flood_fill(
                candidate_coordinate,
                occupied_obstacle_coordinates,
                board_width,
                board_height,
                maximum_cells_to_explore=250,
            )

            if reachable_space_cell_count < own_snake_length:
                heuristic_evaluation_score -= (
                    1000.0 + (own_snake_length - reachable_space_cell_count) * 20.0
                )
            else:
                heuristic_evaluation_score += reachable_space_cell_count * 5.0

            if known_food_coordinates:
                nearest_food_manhattan_distance = min(
                    abs(food_x - candidate_coordinate.x) + abs(food_y - candidate_coordinate.y)
                    for food_x, food_y in known_food_coordinates
                )
                if own_snake_health < 40:
                    heuristic_evaluation_score += 100.0 - nearest_food_manhattan_distance * 15.0
                else:
                    heuristic_evaluation_score += 30.0 - nearest_food_manhattan_distance * 2.0

            distance_from_board_center = abs(candidate_coordinate.x - board_center_x) + abs(
                candidate_coordinate.y - board_center_y
            )
            heuristic_evaluation_score += 10.0 - distance_from_board_center

            scored_candidate_moves.append((heuristic_evaluation_score, candidate_direction))

        scored_candidate_moves.sort(key=lambda scored_entry: scored_entry[0], reverse=True)
        selected_best_direction = scored_candidate_moves[0][1]

        # CHANGE [ISMCTS]: Replace flat 1-ply rollouts with shared UCT across K determinizations
        elapsed_seconds = time.perf_counter() - move_selection_started_timestamp
        remaining_seconds = self.total_move_time_budget_seconds - elapsed_seconds
        det_ms = 0.0
        total_iters = 0
        max_depth = 0

        if (
            remaining_seconds > self.minimum_time_remaining_for_rollouts_seconds
            and len(scored_candidate_moves) > 1
        ):
            det_start = time.perf_counter()
            determinizations = sample_determinized_obstacle_sets(
                blackout_game_state,
                occupied_obstacle_coordinates,
                self.num_determinizations,
            )
            det_ms = (time.perf_counter() - det_start) * 1000.0

            root = _ISMCTSNode()
            deadline = move_selection_started_timestamp + self.total_move_time_budget_seconds
            iter_cap = (
                self.max_iterations_per_determinization * len(determinizations)
                if self.max_iterations_per_determinization > 0
                else 0
            )

            while time.perf_counter() < deadline:
                if iter_cap > 0 and total_iters >= iter_cap:
                    break
                sim_obstacles = set(determinizations[total_iters % len(determinizations)])
                node = root
                sx, sy = own_head_coordinate.x, own_head_coordinate.y
                depth = 0

                # Selection & Expansion
                while depth < self.rollout_horizon_steps:
                    sim_obstacles.add((sx, sy))
                    legal = [
                        (d, sx + d.delta_x, sy + d.delta_y)
                        for d in CardinalDirection
                        if 0 <= sx + d.delta_x < board_width
                        and 0 <= sy + d.delta_y < board_height
                        and (sx + d.delta_x, sy + d.delta_y) not in sim_obstacles
                    ]
                    if not legal:
                        break
                    for d, _, _ in legal:
                        if d in node.children:
                            node.children[d].avails += 1
                    unexpanded = [item for item in legal if item[0] not in node.children]
                    if unexpanded:
                        d, sx, sy = random.choice(unexpanded)
                        child = _ISMCTSNode(move=d, parent=node)
                        node.children[d] = child
                        node = child
                        depth += 1
                        break
                    best_item = max(
                        legal,
                        key=lambda item: (
                            node.children[item[0]].reward / max(1, node.children[item[0]].visits)
                            + self.exploration_constant
                            * math.sqrt(
                                math.log(max(1, node.children[item[0]].avails))
                                / max(1, node.children[item[0]].visits)
                            )
                        ),
                    )
                    d, sx, sy = best_item
                    node = node.children[d]
                    depth += 1

                # Rollout
                alive = True
                for _ in range(self.rollout_horizon_steps - depth):
                    sim_obstacles.add((sx, sy))
                    nxt = [
                        (sx + d.delta_x, sy + d.delta_y)
                        for d in CardinalDirection
                        if 0 <= sx + d.delta_x < board_width
                        and 0 <= sy + d.delta_y < board_height
                        and (sx + d.delta_x, sy + d.delta_y) not in sim_obstacles
                    ]
                    if not nxt:
                        alive = False
                        break
                    sx, sy = random.choice(nxt)

                reward = 1.0 if alive else 0.0
                cursor: Optional[_ISMCTSNode] = node
                while cursor is not None:
                    cursor.visits += 1
                    cursor.reward += reward
                    cursor = cursor.parent

                total_iters += 1
                if depth > max_depth:
                    max_depth = depth

            if root.children:
                refined = [
                    (
                        base_score
                        + (
                            (root.children[d].reward / max(1, root.children[d].visits)) * 200.0
                            if d in root.children
                            else 0.0
                        ),
                        d,
                    )
                    for base_score, d in scored_candidate_moves
                ]
                refined.sort(key=lambda entry: entry[0], reverse=True)
                selected_best_direction = refined[0][1]

        metrics = self._game_metrics.get(blackout_game_state.game.id)
        if metrics is not None:
            metrics["det_ms"].append(det_ms)
            metrics["iters"].append(float(total_iters))
            metrics["depth"].append(float(max_depth))
            metrics["move_ms"].append((time.perf_counter() - move_selection_started_timestamp) * 1000.0)

        return BlackoutMoveDecision(move=selected_best_direction)


def create_blackout_mcts_flask_application(
    blackout_mcts_agent: BlackoutMonteCarloTreeSearchAgent,
) -> Flask:
    flask_application = Flask("Battlesnake Blackout ISMCTS")

    @flask_application.get("/")
    def on_info_request():
        include_name = "kilab" in request.args
        return blackout_mcts_agent.get_agent_info_payload(include_name=include_name)

    @flask_application.post("/start")
    def on_start_request():
        raw_payload = request.get_json()
        blackout_game_state = BlackoutGameState(**raw_payload)
        blackout_mcts_agent.handle_game_start(blackout_game_state)
        return "ok"

    @flask_application.post("/move")
    def on_move_request():
        raw_payload = request.get_json()
        blackout_game_state = BlackoutGameState(**raw_payload)
        move_decision = blackout_mcts_agent.select_move(blackout_game_state)
        return move_decision.model_dump()

    @flask_application.post("/end")
    def on_end_request():
        raw_payload = request.get_json()
        blackout_game_state = BlackoutGameState(**raw_payload)
        blackout_mcts_agent.handle_game_end(blackout_game_state)
        return "ok"

    return flask_application


if __name__ == "__main__":
    server_port = int(os.environ.get("PORT", "8080"))
    if len(sys.argv) > 1:
        server_port = int(sys.argv[1])

    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    blackout_mcts_agent = BlackoutMonteCarloTreeSearchAgent()
    blackout_flask_application = create_blackout_mcts_flask_application(blackout_mcts_agent)
    print(
        f"Running Battlesnake Blackout ISMCTS (K={blackout_mcts_agent.num_determinizations}) "
        f"at http://0.0.0.0:{server_port} (csv={blackout_mcts_agent.csv_log_path})"
    )
    blackout_flask_application.run(host="0.0.0.0", port=server_port, debug=False)
