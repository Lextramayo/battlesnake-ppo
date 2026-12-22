"""
Combined Blackout MCTS Agent — integrates the empirically useful changes from
Food Decay, ISMCTS, and Uncertainty UCT based on the 165-game experiment results.
Minimal diff from snake_blackout_mcts.py (search for '# CHANGE [COMBINED]').

Default settings reflect the best-performing options from each experiment:
    - Food Decay Belief:    FOOD_DECAY_GAMMA=0.15, FOOD_DECAY_REFERENCE=last_seen
                            (15-0 vs baseline across variants; 0.15 beat 0.05 5-2-3;
                             last_seen beat spawn_turn 4-1; ~0 ms overhead)
    - Multi-Ply UCT Tree:   EXPLORATION_C=1.414 with continuous steps_survived/H reward
                            (14-1 = 93.3% at lam=0.0; C=1.414 beat C=0.5 5-0)
    - Root Determinization: ISMCTS_DETERMINIZATIONS=8 (set 0 for plain single-board UCT)
                            (5-0 vs baseline, zero wall/self-collisions)
    - Enemy Tail Release:   ENEMY_TAIL_MODE=optimistic
                            (7-6-2 over conservative; 5-0 vs baseline & random)
    - Frontier Penalty:     UNCERTAINTY_LAMBDA=0.0 (disabled by default; lam=0.0 beat 0.25 4-1)

Parameters (env vars or defaults below):
    ISMCTS_DETERMINIZATIONS=8              # K >= 1 for root determinizations; 0 = no sampling
    EXPLORATION_C=1.414                    # UCB1 exploration constant C
    FOOD_DECAY_GAMMA=0.15                  # Exponential food belief decay rate (0.0 = unweighted)
    FOOD_DECAY_REFERENCE=last_seen         # "last_seen" or "spawn_turn"
    ENEMY_TAIL_MODE=optimistic             # "optimistic" or "conservative"
    UNCERTAINTY_LAMBDA=0.0                 # Frontier penalty in [0.0, 1.0] (0.0 = disabled)
    TOTAL_MOVE_TIME_BUDGET_SECONDS=0.25    # Wall-clock search budget (< 0.50s)
    MAX_COMBINED_ITERATIONS=0              # 0 = time-budgeted; >0 = fixed total UCT iterations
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

# CHANGE [COMBINED]: Tunable parameters (defaulting to empirically winning values) & CSV log settings
DEFAULT_NUM_DETERMINIZATIONS = int(os.environ.get("ISMCTS_DETERMINIZATIONS", "8"))
DEFAULT_EXPLORATION_C = float(os.environ.get("EXPLORATION_C", str(math.sqrt(2.0))))
DEFAULT_FOOD_DECAY_GAMMA = float(os.environ.get("FOOD_DECAY_GAMMA", "0.15"))
DEFAULT_FOOD_DECAY_REFERENCE = os.environ.get("FOOD_DECAY_REFERENCE", "last_seen").strip().lower()
DEFAULT_ENEMY_TAIL_MODE = os.environ.get("ENEMY_TAIL_MODE", "optimistic").strip().lower()
DEFAULT_UNCERTAINTY_LAMBDA = float(os.environ.get("UNCERTAINTY_LAMBDA", "0.0"))
DEFAULT_TOTAL_MOVE_TIME_BUDGET_SECONDS = float(
    os.environ.get("TOTAL_MOVE_TIME_BUDGET_SECONDS", "0.25")
)
DEFAULT_MAX_COMBINED_ITERATIONS = int(os.environ.get("MAX_COMBINED_ITERATIONS", "0"))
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


# CHANGE [COMBINED]: Optimistic visible enemy tail release (configurable to conservative)
def extract_occupied_obstacle_coordinates_partial_observability(
    blackout_game_state: BlackoutGameState,
    enemy_tail_mode: str = "optimistic",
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


# CHANGE [COMBINED]: Optional frontier discount (default lambda=0.0 -> unweighted raw flood-fill)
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
            uncertainty_lambda > 0.0
            and viewer_head is not None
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


# CHANGE [COMBINED]: Shared ISMCTS/UCT tree node & root determinization sampler
class _CombinedUCTNode:
    __slots__ = ("move", "parent", "visits", "avails", "reward", "uncertainty", "children")

    def __init__(
        self,
        move: Optional[CardinalDirection] = None,
        uncertainty: float = 0.0,
        parent: Optional["_CombinedUCTNode"] = None,
    ):
        self.move = move
        self.uncertainty = uncertainty
        self.parent = parent
        self.visits = 0
        self.avails = 1
        self.reward = 0.0
        self.children: Dict[CardinalDirection, "_CombinedUCTNode"] = {}


def sample_determinized_obstacle_sets(
    blackout_game_state: BlackoutGameState,
    base_obstacles: Set[Tuple[int, int]],
    num_determinizations: int,
) -> List[Set[Tuple[int, int]]]:
    """Place alive occluded opponents into valid unobserved cells (K=0 skips sampling)."""
    if num_determinizations <= 0:
        return [set(base_obstacles)]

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
    if not occluded_opponents:
        return [set(base_obstacles)]

    unobserved = [
        (x, y)
        for x in range(width)
        for y in range(height)
        if abs(x - own_head.x) + abs(y - own_head.y) > view_radius and (x, y) not in base_obstacles
    ]
    unobserved_set = set(unobserved)

    determinizations: List[Set[Tuple[int, int]]] = []
    for _ in range(num_determinizations):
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


class BlackoutCombinedMCTSAgent:
    def __init__(
        self,
        total_move_time_budget_seconds: float = DEFAULT_TOTAL_MOVE_TIME_BUDGET_SECONDS,
        minimum_time_remaining_for_rollouts_seconds: float = 0.05,
        rollout_horizon_steps: int = DEFAULT_ROLLOUT_HORIZON_STEPS,
        num_determinizations: int = DEFAULT_NUM_DETERMINIZATIONS,
        exploration_constant: float = DEFAULT_EXPLORATION_C,
        food_decay_gamma: float = DEFAULT_FOOD_DECAY_GAMMA,
        decay_reference: str = DEFAULT_FOOD_DECAY_REFERENCE,
        enemy_tail_mode: str = DEFAULT_ENEMY_TAIL_MODE,
        uncertainty_lambda: float = DEFAULT_UNCERTAINTY_LAMBDA,
        max_iterations: int = DEFAULT_MAX_COMBINED_ITERATIONS,
        log_to_csv: bool = DEFAULT_LOG_TO_CSV,
        log_dir: Path = DEFAULT_LOG_DIR,
    ):
        if decay_reference not in ("last_seen", "spawn_turn"):
            raise ValueError("decay_reference must be 'last_seen' or 'spawn_turn'")
        if enemy_tail_mode not in ("conservative", "optimistic"):
            raise ValueError("enemy_tail_mode must be 'conservative' or 'optimistic'")
        self.total_move_time_budget_seconds = total_move_time_budget_seconds
        self.minimum_time_remaining_for_rollouts_seconds = (
            minimum_time_remaining_for_rollouts_seconds
        )
        self.rollout_horizon_steps = rollout_horizon_steps
        self.num_determinizations = max(0, num_determinizations)
        self.exploration_constant = exploration_constant
        self.food_decay_gamma = max(0.0, food_decay_gamma)
        self.decay_reference = decay_reference
        self.enemy_tail_mode = enemy_tail_mode
        self.uncertainty_lambda = max(0.0, min(1.0, uncertainty_lambda))
        self.max_iterations = max(0, max_iterations)
        self.log_to_csv = log_to_csv

        # CHANGE [COMBINED]: Persistent food memory stores (spawn_turn, last_seen_turn)
        self.persistent_food_coordinates_by_game_id: Dict[
            str, Dict[Tuple[int, int], Tuple[int, int]]
        ] = {}
        session_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_log_path = (
            log_dir
            / (
                f"blackout_combined_k{self.num_determinizations}"
                f"_g{self.food_decay_gamma}_{self.enemy_tail_mode}"
                f"_lam{self.uncertainty_lambda}_{session_ts}.csv"
            )
        )
        self._game_metrics: Dict[str, Dict[str, object]] = {}

    def get_agent_info_payload(self, include_name: bool = False) -> Dict[str, str]:
        agent_info_payload: Dict[str, str] = {
            "apiversion": "1",
            "author": "BattlesnakeResearch",
            "color": "#10B981",
            "head": "default",
            "tail": "default",
        }
        if include_name:
            agent_info_payload["name"] = (
                f"Blackout Combined ("
                f"K={self.num_determinizations}, "
                f"g={self.food_decay_gamma}, "
                f"{self.decay_reference}, "
                f"{self.enemy_tail_mode}, "
                f"lam={self.uncertainty_lambda}, "
                f"C={round(self.exploration_constant, 3)})"
            )
        return agent_info_payload

    def handle_game_start(self, blackout_game_state: BlackoutGameState) -> None:
        game_id = blackout_game_state.game.id
        self.persistent_food_coordinates_by_game_id[game_id] = {}
        self._game_metrics[game_id] = {
            "prev_len": blackout_game_state.you.length,
            "apples": 0,
            "vanished": 0,
            "wasted_turns": 0,
            "chase_counts": {},
            "det_ms": [],
            "iters": [],
            "depth": [],
            "raw_space": [],
            "move_ms": [],
        }

    def handle_game_end(self, blackout_game_state: BlackoutGameState) -> None:
        game_id = blackout_game_state.game.id
        m = self._game_metrics.pop(game_id, None)
        if self.log_to_csv and m is not None:
            move_ms: List[float] = m["move_ms"]  # type: ignore[assignment]
            if move_ms:
                turns = len(move_ms)
                det_ms: List[float] = m["det_ms"]  # type: ignore[assignment]
                iters: List[float] = m["iters"]  # type: ignore[assignment]
                depth: List[float] = m["depth"]  # type: ignore[assignment]
                raw_space: List[float] = m["raw_space"]  # type: ignore[assignment]
                elim = (
                    blackout_game_state.you.elimination_event.cause.value
                    if blackout_game_state.you.elimination_event is not None
                    else "alive"
                )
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
                        "food_decay_gamma",
                        "decay_reference",
                        "enemy_tail_mode",
                        "uncertainty_lambda",
                        "horizon_steps",
                        "time_budget_s",
                        "max_iterations",
                        "apples_eaten",
                        "vanished_remembered_food",
                        "wasted_chase_turns",
                        "avg_det_overhead_ms",
                        "avg_iterations_per_turn",
                        "avg_max_tree_depth",
                        "avg_raw_space",
                        "avg_move_ms",
                        "max_move_ms",
                        "timeouts_over_500ms",
                    ],
                    [
                        datetime.now().isoformat(timespec="seconds"),
                        game_id,
                        turns,
                        blackout_game_state.you.length,
                        blackout_game_state.you.health
                        if blackout_game_state.you.health is not None
                        else 0,
                        elim,
                        self.num_determinizations,
                        round(self.exploration_constant, 4),
                        self.food_decay_gamma,
                        self.decay_reference,
                        self.enemy_tail_mode,
                        self.uncertainty_lambda,
                        self.rollout_horizon_steps,
                        self.total_move_time_budget_seconds,
                        self.max_iterations,
                        m["apples"],
                        m["vanished"],
                        m["wasted_turns"],
                        round(sum(det_ms) / turns, 3),
                        round(sum(iters) / turns, 2),
                        round(sum(depth) / turns, 2),
                        round(sum(raw_space) / turns, 2),
                        round(sum(move_ms) / turns, 3),
                        round(max(move_ms), 3),
                        sum(1 for ms in move_ms if ms > 500.0),
                    ],
                )
                print(f"[Combined] Logged game {game_id} -> {self.csv_log_path}")
        if game_id in self.persistent_food_coordinates_by_game_id:
            del self.persistent_food_coordinates_by_game_id[game_id]

    # CHANGE [COMBINED]: Exponential decay food belief weights w(f) = exp(-gamma * delta_t)
    def synchronize_persistent_food_memory(
        self,
        blackout_game_state: BlackoutGameState,
    ) -> Dict[Tuple[int, int], float]:
        game_identifier = blackout_game_state.game.id
        turn_now = blackout_game_state.turn
        if game_identifier not in self.persistent_food_coordinates_by_game_id:
            self.persistent_food_coordinates_by_game_id[game_identifier] = {}

        remembered_food = self.persistent_food_coordinates_by_game_id[game_identifier]
        currently_visible: Set[Tuple[int, int]] = set()
        for visible_food_item in blackout_game_state.board.food:
            coord = (visible_food_item.x, visible_food_item.y)
            currently_visible.add(coord)
            prev = remembered_food.get(coord)
            spawn_turn = (
                min(prev[0], visible_food_item.spawn_turn)
                if prev
                else visible_food_item.spawn_turn
            )
            remembered_food[coord] = (spawn_turn, turn_now)

        m = self._game_metrics.get(game_identifier)
        if m is not None:
            prev_len: int = m["prev_len"]  # type: ignore[assignment]
            if blackout_game_state.you.length > prev_len:
                m["apples"] = int(m["apples"]) + (blackout_game_state.you.length - prev_len)  # type: ignore[arg-type]
            m["prev_len"] = blackout_game_state.you.length

        own_head_coordinate = blackout_game_state.you.head
        configured_view_radius = blackout_game_state.game.ruleset.settings.viewRadius or 5
        beliefs: Dict[Tuple[int, int], float] = {}

        for coord, (spawn_turn, last_seen_turn) in list(remembered_food.items()):
            if own_head_coordinate is not None:
                dist = abs(coord[0] - own_head_coordinate.x) + abs(coord[1] - own_head_coordinate.y)
                if dist <= configured_view_radius and coord not in currently_visible:
                    del remembered_food[coord]
                    if m is not None:
                        chase_counts: Dict[Tuple[int, int], int] = m["chase_counts"]  # type: ignore[assignment]
                        if coord != (own_head_coordinate.x, own_head_coordinate.y):
                            m["vanished"] = int(m["vanished"]) + 1  # type: ignore[arg-type]
                            m["wasted_turns"] = int(m["wasted_turns"]) + chase_counts.pop(coord, 0)  # type: ignore[arg-type]
                        else:
                            chase_counts.pop(coord, None)
                    continue

            t_ref = (
                spawn_turn
                if self.decay_reference == "spawn_turn"
                else max(spawn_turn, last_seen_turn)
            )
            beliefs[coord] = (
                math.exp(-self.food_decay_gamma * max(0, turn_now - t_ref))
                if self.food_decay_gamma > 0.0
                else 1.0
            )

        return beliefs

    def select_move(self, blackout_game_state: BlackoutGameState) -> BlackoutMoveDecision:
        move_selection_started_timestamp = time.perf_counter()

        known_food_beliefs = self.synchronize_persistent_food_memory(blackout_game_state)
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
        target_by_dir: Dict[CardinalDirection, Optional[Tuple[int, int]]] = {}
        raw_space_by_dir: Dict[CardinalDirection, int] = {}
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
            raw_space_by_dir[candidate_direction] = raw_space

            if weighted_space < own_snake_length:
                heuristic_evaluation_score -= (
                    1000.0 + (own_snake_length - weighted_space) * 20.0
                )
            else:
                heuristic_evaluation_score += weighted_space * 5.0

            # CHANGE [COMBINED]: Exponentially decayed food attraction in heuristic
            best_target: Optional[Tuple[int, int]] = None
            if known_food_beliefs:
                best_food_score = -float("inf")
                for (food_x, food_y), weight in known_food_beliefs.items():
                    dist = abs(food_x - candidate_coordinate.x) + abs(food_y - candidate_coordinate.y)
                    raw = (100.0 - dist * 15.0) if own_snake_health < 40 else (30.0 - dist * 2.0)
                    weighted = weight * raw
                    if weighted > best_food_score:
                        best_food_score = weighted
                        best_target = (food_x, food_y)
                heuristic_evaluation_score += best_food_score
            target_by_dir[candidate_direction] = best_target

            distance_from_board_center = abs(candidate_coordinate.x - board_center_x) + abs(
                candidate_coordinate.y - board_center_y
            )
            heuristic_evaluation_score += 10.0 - distance_from_board_center

            scored_candidate_moves.append((heuristic_evaluation_score, candidate_direction))

        scored_candidate_moves.sort(key=lambda scored_entry: scored_entry[0], reverse=True)
        selected_best_direction = scored_candidate_moves[0][1]

        # CHANGE [COMBINED]: Shared availability-weighted UCT across K determinizations
        # using dense survival reward (steps_survived / H) + decayed food belief bonus.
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

            root = _CombinedUCTNode()
            deadline = move_selection_started_timestamp + self.total_move_time_budget_seconds
            num_dets = len(determinizations)
            use_lambda = self.uncertainty_lambda > 0.0
            horizon = max(1, self.rollout_horizon_steps)

            while time.perf_counter() < deadline:
                if self.max_iterations > 0 and total_iters >= self.max_iterations:
                    break
                sim_obstacles = set(determinizations[total_iters % num_dets])
                node = root
                sx, sy = viewer_head
                depth = 0
                unobserved_steps = 0
                best_belief_hit = 0.0

                # Selection & Expansion
                while depth < horizon:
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
                        u_val = (
                            1.0
                            if use_lambda
                            and abs(sx - viewer_head[0]) + abs(sy - viewer_head[1]) > view_radius
                            else 0.0
                        )
                        child = _CombinedUCTNode(move=d, uncertainty=u_val, parent=node)
                        node.children[d] = child
                        node = child
                        unobserved_steps += int(u_val)
                        hit_w = known_food_beliefs.get((sx, sy), 0.0)
                        if hit_w > best_belief_hit:
                            best_belief_hit = hit_w
                        depth += 1
                        break

                    best_item = max(
                        legal,
                        key=lambda item: (
                            (node.children[item[0]].reward / max(1, node.children[item[0]].visits))
                            - self.uncertainty_lambda * node.children[item[0]].uncertainty
                            + self.exploration_constant
                            * math.sqrt(
                                math.log(max(1, node.children[item[0]].avails))
                                / max(1, node.children[item[0]].visits)
                            )
                        ),
                    )
                    d, sx, sy = best_item
                    node = node.children[d]
                    unobserved_steps += int(node.uncertainty)
                    hit_w = known_food_beliefs.get((sx, sy), 0.0)
                    if hit_w > best_belief_hit:
                        best_belief_hit = hit_w
                    depth += 1

                # Rollout
                steps_survived = depth
                for _ in range(horizon - depth):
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
                    if use_lambda and abs(sx - viewer_head[0]) + abs(sy - viewer_head[1]) > view_radius:
                        unobserved_steps += 1
                    hit_w = known_food_beliefs.get((sx, sy), 0.0)
                    if hit_w > best_belief_hit:
                        best_belief_hit = hit_w

                survival_frac = steps_survived / horizon
                if use_lambda:
                    unobserved_frac = unobserved_steps / max(1, steps_survived)
                    survival_frac *= max(0.0, 1.0 - self.uncertainty_lambda * unobserved_frac)
                reward = survival_frac + (0.25 * best_belief_hit if steps_survived == horizon else 0.0)

                cursor: Optional[_CombinedUCTNode] = node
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

        m = self._game_metrics.get(blackout_game_state.game.id)
        if m is not None:
            target = target_by_dir.get(selected_best_direction)
            if (
                target is not None
                and abs(target[0] - viewer_head[0]) + abs(target[1] - viewer_head[1]) > view_radius
            ):
                chase_counts: Dict[Tuple[int, int], int] = m["chase_counts"]  # type: ignore[assignment]
                chase_counts[target] = chase_counts.get(target, 0) + 1
            m["det_ms"].append(det_ms)  # type: ignore[attr-defined]
            m["iters"].append(float(total_iters))  # type: ignore[attr-defined]
            m["depth"].append(float(max_depth))  # type: ignore[attr-defined]
            m["raw_space"].append(float(raw_space_by_dir[selected_best_direction]))  # type: ignore[attr-defined]
            m["move_ms"].append((time.perf_counter() - move_selection_started_timestamp) * 1000.0)  # type: ignore[attr-defined]

        return BlackoutMoveDecision(move=selected_best_direction)


def create_blackout_mcts_flask_application(
    blackout_mcts_agent: BlackoutCombinedMCTSAgent,
) -> Flask:
    flask_application = Flask("Battlesnake Blackout Combined MCTS")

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
    blackout_mcts_agent = BlackoutCombinedMCTSAgent()
    blackout_flask_application = create_blackout_mcts_flask_application(blackout_mcts_agent)
    print(
        f"Running {blackout_mcts_agent.get_agent_info_payload(include_name=True)['name']} "
        f"at http://0.0.0.0:{server_port} (csv={blackout_mcts_agent.csv_log_path})"
    )
    blackout_flask_application.run(host="0.0.0.0", port=server_port, debug=False)
