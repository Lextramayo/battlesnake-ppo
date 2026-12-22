"""
Uncertainty-Penalized UCT (Conservative vs. Optimistic Hidden-Opponent &
Frontier Uncertainty) for Battlesnake Blackout.

Parameters (env vars or defaults below):
    UNCERTAINTY_LAMBDA=0.25                # Frontier penalty in {0.0, 0.25, 0.5}
    ENEMY_TAIL_MODE=conservative           # "conservative" or "optimistic"
    UCT_EXPLORATION_C=1.414                # UCB1 exploration constant C
    TOTAL_MOVE_TIME_BUDGET_SECONDS=0.25    # Wall-clock search budget (< 0.50s)
    MAX_UCT_ITERATIONS=0                   # 0 = time-budgeted; >0 = fixed cap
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

# CHANGE [UNCERTAINTY]: Tunable parameters & CSV log settings
DEFAULT_UNCERTAINTY_LAMBDA = float(os.environ.get("UNCERTAINTY_LAMBDA", "0.25"))
DEFAULT_ENEMY_TAIL_MODE = os.environ.get("ENEMY_TAIL_MODE", "conservative").strip().lower()
DEFAULT_UCT_EXPLORATION_C = float(os.environ.get("UCT_EXPLORATION_C", str(math.sqrt(2.0))))
DEFAULT_TOTAL_MOVE_TIME_BUDGET_SECONDS = float(
    os.environ.get("TOTAL_MOVE_TIME_BUDGET_SECONDS", "0.25")
)
DEFAULT_MAX_UCT_ITERATIONS = int(os.environ.get("MAX_UCT_ITERATIONS", "0"))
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


# CHANGE [UNCERTAINTY]: Add optional optimistic enemy tail release mode
def extract_occupied_obstacle_coordinates_partial_observability(
    blackout_game_state: BlackoutGameState,
    enemy_tail_mode: str = "conservative",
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
        elif enemy_tail_mode == "optimistic":
            for segment_coordinate in visible_body_segments[:-1]:
                occupied_obstacle_coordinates.add(
                    (segment_coordinate.x, segment_coordinate.y)
                )
            tail_visible = bool(snake_state.body) and is_coordinate_visible_and_on_board(
                snake_state.body[-1], board_width, board_height
            )
            enemy_health = snake_state.health if snake_state.health is not None else 100
            if not tail_visible or enemy_health == 100 or len(visible_body_segments) <= 2:
                tail = visible_body_segments[-1]
                occupied_obstacle_coordinates.add((tail.x, tail.y))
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


# CHANGE [UNCERTAINTY]: Discount unobserved cells beyond viewRadius by (1 - lambda)
def count_reachable_cells_via_flood_fill(
    starting_coordinate: BlackoutBoardCoordinate,
    obstacle_coordinates: Set[Tuple[int, int]],
    board_width: int,
    board_height: int,
    maximum_cells_to_explore: int = 250,
    viewer_head: Optional[Tuple[int, int]] = None,
    view_radius: int = 5,
    uncertainty_lambda: float = 0.0,
) -> Tuple[float, int]:
    starting_coordinate_tuple = (starting_coordinate.x, starting_coordinate.y)
    if starting_coordinate_tuple in obstacle_coordinates:
        return 0.0, 0

    visited_coordinates: Set[Tuple[int, int]] = {starting_coordinate_tuple}
    breadth_first_queue: deque[BlackoutBoardCoordinate] = deque([starting_coordinate])
    raw_count = 0
    weighted_count = 0.0
    unobserved_weight = max(0.0, 1.0 - uncertainty_lambda)

    while breadth_first_queue and raw_count < maximum_cells_to_explore:
        current_coordinate = breadth_first_queue.popleft()
        raw_count += 1
        if (
            viewer_head is not None
            and abs(current_coordinate.x - viewer_head[0])
            + abs(current_coordinate.y - viewer_head[1])
            > view_radius
        ):
            weighted_count += unobserved_weight
        else:
            weighted_count += 1.0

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

    return weighted_count, raw_count


# CHANGE [UNCERTAINTY]: Lightweight UCT node storing cell uncertainty U(cell) in {0.0, 1.0}
class _UncertaintyUCTNode:
    __slots__ = ("cell", "parent", "visits", "reward", "uncertainty", "children")

    def __init__(
        self,
        cell: Tuple[int, int],
        uncertainty: float = 0.0,
        parent: Optional["_UncertaintyUCTNode"] = None,
    ):
        self.cell = cell
        self.uncertainty = uncertainty
        self.parent = parent
        self.visits = 0
        self.reward = 0.0
        self.children: Dict[CardinalDirection, "_UncertaintyUCTNode"] = {}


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
        uncertainty_lambda: float = DEFAULT_UNCERTAINTY_LAMBDA,
        enemy_tail_mode: str = DEFAULT_ENEMY_TAIL_MODE,
        exploration_constant: float = DEFAULT_UCT_EXPLORATION_C,
        max_uct_iterations: int = DEFAULT_MAX_UCT_ITERATIONS,
        log_to_csv: bool = DEFAULT_LOG_TO_CSV,
        log_dir: Path = DEFAULT_LOG_DIR,
    ):
        if enemy_tail_mode not in ("conservative", "optimistic"):
            raise ValueError("enemy_tail_mode must be 'conservative' or 'optimistic'")
        self.total_move_time_budget_seconds = total_move_time_budget_seconds
        self.minimum_time_remaining_for_rollouts_seconds = (
            minimum_time_remaining_for_rollouts_seconds
        )
        self.rollout_budget_per_candidate_seconds = rollout_budget_per_candidate_seconds
        self.rollout_horizon_steps = rollout_horizon_steps
        self.maximum_candidate_branches_for_rollout = maximum_candidate_branches_for_rollout
        self.persistent_food_coordinates_by_game_id: Dict[str, Set[Tuple[int, int]]] = {}
        # CHANGE [UNCERTAINTY]: Uncertainty parameters + per-session CSV log file
        self.uncertainty_lambda = max(0.0, min(1.0, uncertainty_lambda))
        self.enemy_tail_mode = enemy_tail_mode
        self.exploration_constant = exploration_constant
        self.max_uct_iterations = max_uct_iterations
        self.log_to_csv = log_to_csv
        session_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_log_path = (
            log_dir
            / f"blackout_uncertainty_uct_{self.enemy_tail_mode}_lam{self.uncertainty_lambda}_{session_ts}.csv"
        )
        self._game_metrics: Dict[str, Dict[str, List[float]]] = {}

    def get_agent_info_payload(self, include_name: bool = False) -> Dict[str, str]:
        agent_info_payload: Dict[str, str] = {
            "apiversion": "1",
            "author": "BattlesnakeResearch",
            "color": "#A855F7",
            "head": "default",
            "tail": "default",
        }
        if include_name:
            agent_info_payload["name"] = (
                f"Blackout Uncertainty UCT ({self.enemy_tail_mode}, lam={self.uncertainty_lambda}, C={self.exploration_constant})"
            )
        return agent_info_payload

    def handle_game_start(self, blackout_game_state: BlackoutGameState) -> None:
        game_id = blackout_game_state.game.id
        self.persistent_food_coordinates_by_game_id[game_id] = set()
        self._game_metrics[game_id] = {
            "weighted_space": [],
            "raw_space": [],
            "iters": [],
            "move_ms": [],
        }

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
                    "enemy_tail_mode",
                    "uncertainty_lambda",
                    "exploration_c",
                    "horizon_steps",
                    "time_budget_s",
                    "max_uct_iters",
                    "avg_weighted_space",
                    "avg_raw_space",
                    "avg_iterations_per_turn",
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
                    self.enemy_tail_mode,
                    self.uncertainty_lambda,
                    round(self.exploration_constant, 4),
                    self.rollout_horizon_steps,
                    self.total_move_time_budget_seconds,
                    self.max_uct_iterations,
                    round(sum(metrics["weighted_space"]) / turns, 2),
                    round(sum(metrics["raw_space"]) / turns, 2),
                    round(sum(metrics["iters"]) / turns, 2),
                    round(sum(metrics["move_ms"]) / turns, 3),
                    round(max(metrics["move_ms"]), 3),
                    timeouts,
                ],
            )
            print(f"[UncertaintyUCT] Logged game {game_id} -> {self.csv_log_path}")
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

        viewer_head = (own_head_coordinate.x, own_head_coordinate.y)
        view_radius = blackout_game_state.game.ruleset.settings.viewRadius or 5
        board_width = blackout_game_state.board.width
        board_height = blackout_game_state.board.height
        occupied_obstacle_coordinates = (
            extract_occupied_obstacle_coordinates_partial_observability(
                blackout_game_state,
                enemy_tail_mode=self.enemy_tail_mode,
            )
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
        space_by_dir: Dict[CardinalDirection, Tuple[float, int]] = {}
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

            weighted_space, raw_space = count_reachable_cells_via_flood_fill(
                candidate_coordinate,
                occupied_obstacle_coordinates,
                board_width,
                board_height,
                maximum_cells_to_explore=250,
                viewer_head=viewer_head,
                view_radius=view_radius,
                uncertainty_lambda=self.uncertainty_lambda,
            )
            space_by_dir[candidate_direction] = (weighted_space, raw_space)

            if weighted_space < own_snake_length:
                heuristic_evaluation_score -= (
                    1000.0 + (own_snake_length - weighted_space) * 20.0
                )
            else:
                heuristic_evaluation_score += weighted_space * 5.0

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

        # CHANGE [UNCERTAINTY]: Uncertainty-penalized UCT selection & rollout reward
        elapsed_seconds = time.perf_counter() - move_selection_started_timestamp
        remaining_seconds = self.total_move_time_budget_seconds - elapsed_seconds
        total_iters = 0

        if (
            remaining_seconds > self.minimum_time_remaining_for_rollouts_seconds
            and len(scored_candidate_moves) > 1
        ):
            root = _UncertaintyUCTNode(cell=viewer_head)
            deadline = move_selection_started_timestamp + self.total_move_time_budget_seconds

            while time.perf_counter() < deadline:
                if self.max_uct_iterations > 0 and total_iters >= self.max_uct_iterations:
                    break
                sim_obstacles = set(occupied_obstacle_coordinates)
                node = root
                sx, sy = viewer_head
                depth = 0
                unobserved_steps = 0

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
                    unexpanded = [item for item in legal if item[0] not in node.children]
                    if unexpanded:
                        d, sx, sy = random.choice(unexpanded)
                        u_val = (
                            1.0
                            if abs(sx - viewer_head[0]) + abs(sy - viewer_head[1]) > view_radius
                            else 0.0
                        )
                        child = _UncertaintyUCTNode(cell=(sx, sy), uncertainty=u_val, parent=node)
                        node.children[d] = child
                        node = child
                        unobserved_steps += int(u_val)
                        depth += 1
                        break
                    parent_n = max(1, node.visits)
                    best_d = max(
                        node.children,
                        key=lambda d: (
                            (node.children[d].reward / max(1, node.children[d].visits))
                            - self.uncertainty_lambda * node.children[d].uncertainty
                            + self.exploration_constant
                            * math.sqrt(math.log(parent_n) / max(1, node.children[d].visits))
                        ),
                    )
                    node = node.children[best_d]
                    sx, sy = node.cell
                    unobserved_steps += int(node.uncertainty)
                    depth += 1

                steps_survived = depth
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
                        break
                    sx, sy = random.choice(nxt)
                    steps_survived += 1
                    if abs(sx - viewer_head[0]) + abs(sy - viewer_head[1]) > view_radius:
                        unobserved_steps += 1

                unobserved_frac = unobserved_steps / max(1, steps_survived)
                reward = (steps_survived / max(1, self.rollout_horizon_steps)) * max(
                    0.0, 1.0 - self.uncertainty_lambda * unobserved_frac
                )
                cursor: Optional[_UncertaintyUCTNode] = node
                while cursor is not None:
                    cursor.visits += 1
                    cursor.reward += reward
                    cursor = cursor.parent
                total_iters += 1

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
            w_space, r_space = space_by_dir[selected_best_direction]
            metrics["weighted_space"].append(w_space)
            metrics["raw_space"].append(float(r_space))
            metrics["iters"].append(float(total_iters))
            metrics["move_ms"].append((time.perf_counter() - move_selection_started_timestamp) * 1000.0)

        return BlackoutMoveDecision(move=selected_best_direction)


def create_blackout_mcts_flask_application(
    blackout_mcts_agent: BlackoutMonteCarloTreeSearchAgent,
) -> Flask:
    flask_application = Flask("Battlesnake Blackout Uncertainty UCT")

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
        f"Running Battlesnake Blackout Uncertainty UCT "
        f"(tail={blackout_mcts_agent.enemy_tail_mode}, lam={blackout_mcts_agent.uncertainty_lambda}) "
        f"at http://0.0.0.0:{server_port} (csv={blackout_mcts_agent.csv_log_path})"
    )
    blackout_flask_application.run(host="0.0.0.0", port=server_port, debug=False)
