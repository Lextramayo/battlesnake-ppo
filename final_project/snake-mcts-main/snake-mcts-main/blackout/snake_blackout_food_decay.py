"""
spawn_turn-Aware Exponential Decay Persistent Food Belief for Battlesnake Blackout.

Parameters (env vars or defaults below):
    FOOD_DECAY_GAMMA=0.05                     # Decay rate gamma in {0.0, 0.05, 0.15}
    FOOD_DECAY_REFERENCE=last_seen            # "last_seen" or "spawn_turn"
    ROLLOUT_BUDGET_PER_CANDIDATE_SECONDS=0.040 # Wall-clock budget per branch
    MAX_ROLLOUTS_PER_CANDIDATE=0              # 0 = time-budgeted; >0 = fixed cap
    TOTAL_MOVE_TIME_BUDGET_SECONDS=0.25       # Overall move budget (< 0.50s)
    ROLLOUT_HORIZON_STEPS=10                  # Playout depth H
    LOG_TO_CSV=1                              # 1 = write timestamped CSV log on /end
    LOG_DIR=logs                              # Output folder for CSV logs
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

# CHANGE [FOOD_DECAY]: Tunable parameters & CSV log settings
DEFAULT_FOOD_DECAY_GAMMA = float(os.environ.get("FOOD_DECAY_GAMMA", "0.05"))
DEFAULT_FOOD_DECAY_REFERENCE = os.environ.get("FOOD_DECAY_REFERENCE", "last_seen").strip().lower()
DEFAULT_TOTAL_MOVE_TIME_BUDGET_SECONDS = float(
    os.environ.get("TOTAL_MOVE_TIME_BUDGET_SECONDS", "0.25")
)
DEFAULT_ROLLOUT_BUDGET_PER_CANDIDATE_SECONDS = float(
    os.environ.get("ROLLOUT_BUDGET_PER_CANDIDATE_SECONDS", "0.040")
)
DEFAULT_MAX_ROLLOUTS_PER_CANDIDATE = int(os.environ.get("MAX_ROLLOUTS_PER_CANDIDATE", "0"))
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
        minimum_time_remaining_for_rollouts_seconds: float = 0.15,
        rollout_budget_per_candidate_seconds: float = DEFAULT_ROLLOUT_BUDGET_PER_CANDIDATE_SECONDS,
        rollout_horizon_steps: int = DEFAULT_ROLLOUT_HORIZON_STEPS,
        maximum_candidate_branches_for_rollout: int = 3,
        food_decay_gamma: float = DEFAULT_FOOD_DECAY_GAMMA,
        decay_reference: str = DEFAULT_FOOD_DECAY_REFERENCE,
        max_rollouts_per_candidate: int = DEFAULT_MAX_ROLLOUTS_PER_CANDIDATE,
        log_to_csv: bool = DEFAULT_LOG_TO_CSV,
        log_dir: Path = DEFAULT_LOG_DIR,
    ):
        if decay_reference not in ("last_seen", "spawn_turn"):
            raise ValueError("decay_reference must be 'last_seen' or 'spawn_turn'")
        self.total_move_time_budget_seconds = total_move_time_budget_seconds
        self.minimum_time_remaining_for_rollouts_seconds = (
            minimum_time_remaining_for_rollouts_seconds
        )
        self.rollout_budget_per_candidate_seconds = rollout_budget_per_candidate_seconds
        self.rollout_horizon_steps = rollout_horizon_steps
        self.maximum_candidate_branches_for_rollout = maximum_candidate_branches_for_rollout
        # CHANGE [FOOD_DECAY]: Store (spawn_turn, last_seen_turn) metadata instead of binary Set
        self.persistent_food_coordinates_by_game_id: Dict[
            str, Dict[Tuple[int, int], Tuple[int, int]]
        ] = {}
        self.food_decay_gamma = max(0.0, food_decay_gamma)
        self.decay_reference = decay_reference
        self.max_rollouts_per_candidate = max_rollouts_per_candidate
        self.log_to_csv = log_to_csv
        session_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_log_path = (
            log_dir
            / f"blackout_food_decay_g{self.food_decay_gamma}_{self.decay_reference}_{session_ts}.csv"
        )
        self._game_metrics: Dict[str, Dict[str, object]] = {}

    def get_agent_info_payload(self, include_name: bool = False) -> Dict[str, str]:
        agent_info_payload: Dict[str, str] = {
            "apiversion": "1",
            "author": "BattlesnakeResearch",
            "color": "#F59E0B",
            "head": "default",
            "tail": "default",
        }
        if include_name:
            agent_info_payload["name"] = (
                f"Blackout Food Decay (g={self.food_decay_gamma}, {self.decay_reference})"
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
            "move_ms": [],
        }

    def handle_game_end(self, blackout_game_state: BlackoutGameState) -> None:
        game_id = blackout_game_state.game.id
        m = self._game_metrics.pop(game_id, None)
        if self.log_to_csv and m is not None:
            move_ms: List[float] = m["move_ms"]  # type: ignore[assignment]
            if move_ms:
                turns = len(move_ms)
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
                        "food_decay_gamma",
                        "decay_reference",
                        "horizon_steps",
                        "time_budget_s",
                        "rollout_budget_s",
                        "max_rollouts_per_candidate",
                        "apples_eaten",
                        "vanished_remembered_food",
                        "wasted_chase_turns",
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
                        self.food_decay_gamma,
                        self.decay_reference,
                        self.rollout_horizon_steps,
                        self.total_move_time_budget_seconds,
                        self.rollout_budget_per_candidate_seconds,
                        self.max_rollouts_per_candidate,
                        m["apples"],
                        m["vanished"],
                        m["wasted_turns"],
                        round(sum(move_ms) / turns, 3),
                        round(max(move_ms), 3),
                        sum(1 for ms in move_ms if ms > 500.0),
                    ],
                )
                print(f"[FoodDecay] Logged game {game_id} -> {self.csv_log_path}")
        if game_id in self.persistent_food_coordinates_by_game_id:
            del self.persistent_food_coordinates_by_game_id[game_id]

    # CHANGE [FOOD_DECAY]: Return {coord: exp(-gamma * delta_t)} belief weights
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
            spawn_turn = min(prev[0], visible_food_item.spawn_turn) if prev else visible_food_item.spawn_turn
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

            t_ref = spawn_turn if self.decay_reference == "spawn_turn" else max(spawn_turn, last_seen_turn)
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
        target_by_dir: Dict[CardinalDirection, Optional[Tuple[int, int]]] = {}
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

            # CHANGE [FOOD_DECAY]: Scale food utility by exponential decay belief w(f)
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

        elapsed_heuristic_seconds = time.perf_counter() - move_selection_started_timestamp
        remaining_time_budget_seconds = (
            self.total_move_time_budget_seconds - elapsed_heuristic_seconds
        )

        if (
            remaining_time_budget_seconds > self.minimum_time_remaining_for_rollouts_seconds
            and len(scored_candidate_moves) > 1
        ):
            top_candidate_branches = scored_candidate_moves[
                : self.maximum_candidate_branches_for_rollout
            ]
            rollout_refined_scores: List[Tuple[float, CardinalDirection]] = []

            for base_heuristic_score, candidate_direction in top_candidate_branches:
                total_rollout_reward = 0.0
                completed_rollout_simulations = 0
                candidate_rollout_started_timestamp = time.perf_counter()

                while (
                    time.perf_counter() - candidate_rollout_started_timestamp
                    < self.rollout_budget_per_candidate_seconds
                ):
                    if (
                        self.max_rollouts_per_candidate > 0
                        and completed_rollout_simulations >= self.max_rollouts_per_candidate
                    ):
                        break
                    completed_rollout_simulations += 1
                    simulated_head_coordinate = BlackoutBoardCoordinate(
                        x=own_head_coordinate.x + candidate_direction.delta_x,
                        y=own_head_coordinate.y + candidate_direction.delta_y,
                    )
                    simulated_obstacle_coordinates = set(occupied_obstacle_coordinates)
                    simulated_snake_remained_alive = True
                    best_belief_hit = known_food_beliefs.get(
                        (simulated_head_coordinate.x, simulated_head_coordinate.y), 0.0
                    )

                    for _ in range(self.rollout_horizon_steps):
                        simulated_obstacle_coordinates.add(
                            (simulated_head_coordinate.x, simulated_head_coordinate.y)
                        )
                        valid_rollout_next_coordinates = [
                            next_coordinate
                            for next_coordinate, _ in collect_in_bounds_neighbor_moves(
                                simulated_head_coordinate,
                                board_width,
                                board_height,
                            )
                            if (next_coordinate.x, next_coordinate.y)
                            not in simulated_obstacle_coordinates
                        ]
                        if not valid_rollout_next_coordinates:
                            simulated_snake_remained_alive = False
                            break
                        simulated_head_coordinate = random.choice(valid_rollout_next_coordinates)
                        hit_w = known_food_beliefs.get(
                            (simulated_head_coordinate.x, simulated_head_coordinate.y), 0.0
                        )
                        if hit_w > best_belief_hit:
                            best_belief_hit = hit_w

                    if simulated_snake_remained_alive:
                        total_rollout_reward += 1.0 + 0.25 * best_belief_hit

                avg_rollout_reward = (
                    total_rollout_reward / completed_rollout_simulations
                    if completed_rollout_simulations > 0
                    else 0.0
                )
                combined_refined_score = base_heuristic_score + (avg_rollout_reward * 200.0)
                rollout_refined_scores.append((combined_refined_score, candidate_direction))

            rollout_refined_scores.sort(key=lambda scored_entry: scored_entry[0], reverse=True)
            selected_best_direction = rollout_refined_scores[0][1]

        m = self._game_metrics.get(blackout_game_state.game.id)
        if m is not None:
            target = target_by_dir.get(selected_best_direction)
            view_radius = blackout_game_state.game.ruleset.settings.viewRadius or 5
            if (
                target is not None
                and abs(target[0] - own_head_coordinate.x) + abs(target[1] - own_head_coordinate.y)
                > view_radius
            ):
                chase_counts: Dict[Tuple[int, int], int] = m["chase_counts"]  # type: ignore[assignment]
                chase_counts[target] = chase_counts.get(target, 0) + 1
            move_ms: List[float] = m["move_ms"]  # type: ignore[assignment]
            move_ms.append((time.perf_counter() - move_selection_started_timestamp) * 1000.0)

        return BlackoutMoveDecision(move=selected_best_direction)


def create_blackout_mcts_flask_application(
    blackout_mcts_agent: BlackoutMonteCarloTreeSearchAgent,
) -> Flask:
    flask_application = Flask("Battlesnake Blackout Food Decay")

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
        f"Running Battlesnake Blackout Food Decay "
        f"(gamma={blackout_mcts_agent.food_decay_gamma}, ref={blackout_mcts_agent.decay_reference}) "
        f"at http://0.0.0.0:{server_port} (csv={blackout_mcts_agent.csv_log_path})"
    )
    blackout_flask_application.run(host="0.0.0.0", port=server_port, debug=False)
