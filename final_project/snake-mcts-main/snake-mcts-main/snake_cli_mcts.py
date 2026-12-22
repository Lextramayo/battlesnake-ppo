import logging
import os
import random
import sys
import time
from collections import deque
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

from flask import Flask, request
from pydantic import BaseModel


class CliBoardCoordinate(BaseModel):
    x: int
    y: int


class CliRoyaleSettings(BaseModel):
    shrinkEveryNTurns: int


class CliSquadSettings(BaseModel):
    allowBodyCollisions: bool
    sharedElimination: bool
    sharedHealth: bool
    sharedLength: bool


class CliRulesetSettings(BaseModel):
    foodSpawnChance: int
    minimumFood: int
    hazardDamagePerTurn: int
    hazardMap: Optional[str] = ""
    hazardMapAuthor: Optional[str] = ""
    royale: CliRoyaleSettings
    squad: CliSquadSettings


class CliRuleset(BaseModel):
    name: str
    version: str
    settings: CliRulesetSettings


class CliGameMetadata(BaseModel):
    id: str
    ruleset: CliRuleset
    map: Optional[str] = "standard"
    timeout: int
    source: Optional[str] = ""


class CliSnakeCustomizations(BaseModel):
    color: str
    head: Optional[str] = "default"
    tail: Optional[str] = "default"


class CliSnakeState(BaseModel):
    id: str
    name: str
    latency: Optional[str] = "0"
    health: int
    body: List[CliBoardCoordinate]
    head: CliBoardCoordinate
    length: int
    shout: Optional[str] = ""
    squad: Optional[str] = ""
    customizations: CliSnakeCustomizations


class CliBoardState(BaseModel):
    height: int
    width: int
    snakes: List[CliSnakeState]
    food: List[CliBoardCoordinate]
    hazards: List[CliBoardCoordinate]


class CliGameState(BaseModel):
    game: CliGameMetadata
    turn: int
    board: CliBoardState
    you: CliSnakeState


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


class CliMoveDecision(BaseModel):
    move: CardinalDirection


def calculate_manhattan_distance(
    first_coordinate: CliBoardCoordinate,
    second_coordinate: CliBoardCoordinate,
) -> int:
    return abs(first_coordinate.x - second_coordinate.x) + abs(
        first_coordinate.y - second_coordinate.y
    )


def collect_in_bounds_neighbor_moves(
    origin_coordinate: CliBoardCoordinate,
    board_width: int,
    board_height: int,
) -> List[Tuple[CliBoardCoordinate, CardinalDirection]]:
    in_bounds_neighbor_moves: List[Tuple[CliBoardCoordinate, CardinalDirection]] = []
    for candidate_direction in CardinalDirection:
        neighbor_x = origin_coordinate.x + candidate_direction.delta_x
        neighbor_y = origin_coordinate.y + candidate_direction.delta_y
        if 0 <= neighbor_x < board_width and 0 <= neighbor_y < board_height:
            in_bounds_neighbor_moves.append(
                (CliBoardCoordinate(x=neighbor_x, y=neighbor_y), candidate_direction)
            )
    return in_bounds_neighbor_moves


def extract_occupied_obstacle_coordinates_full_observability(
    cli_game_state: CliGameState,
) -> Set[Tuple[int, int]]:
    occupied_obstacle_coordinates: Set[Tuple[int, int]] = set()
    for snake_state in cli_game_state.board.snakes:
        body_segments = snake_state.body
        if not body_segments:
            continue
        for segment_coordinate in body_segments[:-1]:
            occupied_obstacle_coordinates.add((segment_coordinate.x, segment_coordinate.y))
        snake_just_ate_or_is_short = snake_state.health == 100 or len(body_segments) <= 2
        if snake_just_ate_or_is_short:
            tail_coordinate = body_segments[-1]
            occupied_obstacle_coordinates.add((tail_coordinate.x, tail_coordinate.y))
    return occupied_obstacle_coordinates


def identify_lethal_opponent_head_danger_coordinates(
    cli_game_state: CliGameState,
) -> Set[Tuple[int, int]]:
    lethal_head_danger_coordinates: Set[Tuple[int, int]] = set()
    own_snake_length = cli_game_state.you.length
    own_snake_identifier = cli_game_state.you.id
    board_width = cli_game_state.board.width
    board_height = cli_game_state.board.height

    for snake_state in cli_game_state.board.snakes:
        if snake_state.id == own_snake_identifier:
            continue
        if snake_state.length >= own_snake_length:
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
    starting_coordinate: CliBoardCoordinate,
    obstacle_coordinates: Set[Tuple[int, int]],
    board_width: int,
    board_height: int,
    maximum_cells_to_explore: int = 250,
) -> int:
    starting_coordinate_tuple = (starting_coordinate.x, starting_coordinate.y)
    if starting_coordinate_tuple in obstacle_coordinates:
        return 0

    visited_coordinates: Set[Tuple[int, int]] = {starting_coordinate_tuple}
    breadth_first_queue: deque[CliBoardCoordinate] = deque([starting_coordinate])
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


class CliMonteCarloTreeSearchAgent:
    def __init__(
        self,
        total_move_time_budget_seconds: float = 0.25,
        minimum_time_remaining_for_rollouts_seconds: float = 0.15,
        rollout_budget_per_candidate_seconds: float = 0.040,
        rollout_horizon_steps: int = 10,
        maximum_candidate_branches_for_rollout: int = 3,
    ):
        self.total_move_time_budget_seconds = total_move_time_budget_seconds
        self.minimum_time_remaining_for_rollouts_seconds = (
            minimum_time_remaining_for_rollouts_seconds
        )
        self.rollout_budget_per_candidate_seconds = rollout_budget_per_candidate_seconds
        self.rollout_horizon_steps = rollout_horizon_steps
        self.maximum_candidate_branches_for_rollout = maximum_candidate_branches_for_rollout

    def get_agent_info_payload(self) -> Dict[str, str]:
        return {
            "apiversion": "1",
            "author": "BattlesnakeResearch",
            "color": "#00FF66",
            "head": "default",
            "tail": "default",
        }

    def handle_game_start(self, cli_game_state: CliGameState) -> None:
        return None

    def handle_game_end(self, cli_game_state: CliGameState) -> None:
        return None

    def select_move(self, cli_game_state: CliGameState) -> CliMoveDecision:
        move_selection_started_timestamp = time.time()

        own_head_coordinate = cli_game_state.you.head
        board_width = cli_game_state.board.width
        board_height = cli_game_state.board.height
        occupied_obstacle_coordinates = extract_occupied_obstacle_coordinates_full_observability(
            cli_game_state
        )
        lethal_head_danger_coordinates = identify_lethal_opponent_head_danger_coordinates(
            cli_game_state
        )

        all_in_bounds_moves = collect_in_bounds_neighbor_moves(
            own_head_coordinate,
            board_width,
            board_height,
        )
        non_colliding_candidate_moves: List[Tuple[CliBoardCoordinate, CardinalDirection]] = []
        for candidate_coordinate, candidate_direction in all_in_bounds_moves:
            candidate_coordinate_tuple = (candidate_coordinate.x, candidate_coordinate.y)
            if candidate_coordinate_tuple not in occupied_obstacle_coordinates:
                non_colliding_candidate_moves.append(
                    (candidate_coordinate, candidate_direction)
                )

        if not non_colliding_candidate_moves:
            return CliMoveDecision(move=CardinalDirection.UP)

        scored_candidate_moves: List[Tuple[float, CardinalDirection]] = []
        own_snake_length = cli_game_state.you.length
        own_snake_health = cli_game_state.you.health
        visible_food_coordinates: Set[Tuple[int, int]] = {
            (food_coordinate.x, food_coordinate.y)
            for food_coordinate in cli_game_state.board.food
        }
        board_center_x = board_width // 2
        board_center_y = board_height // 2

        for candidate_coordinate, candidate_direction in non_colliding_candidate_moves:
            candidate_coordinate_tuple = (candidate_coordinate.x, candidate_coordinate.y)
            heuristic_evaluation_score = 0.0

            if candidate_coordinate_tuple in lethal_head_danger_coordinates:
                heuristic_evaluation_score -= 500.0
            else:
                heuristic_evaluation_score += 50.0

            simulated_obstacles_after_step = set(occupied_obstacle_coordinates)
            simulated_obstacles_after_step.add(candidate_coordinate_tuple)
            reachable_space_cell_count = count_reachable_cells_via_flood_fill(
                candidate_coordinate,
                simulated_obstacles_after_step,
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

            if visible_food_coordinates:
                nearest_food_manhattan_distance = min(
                    abs(food_x - candidate_coordinate.x) + abs(food_y - candidate_coordinate.y)
                    for food_x, food_y in visible_food_coordinates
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

        elapsed_heuristic_seconds = time.time() - move_selection_started_timestamp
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
                survived_simulation_count = 0
                completed_rollout_simulations = 0
                candidate_rollout_started_timestamp = time.time()

                while (
                    time.time() - candidate_rollout_started_timestamp
                    < self.rollout_budget_per_candidate_seconds
                ):
                    completed_rollout_simulations += 1
                    simulated_head_coordinate = CliBoardCoordinate(
                        x=own_head_coordinate.x + candidate_direction.delta_x,
                        y=own_head_coordinate.y + candidate_direction.delta_y,
                    )
                    simulated_obstacle_coordinates = set(occupied_obstacle_coordinates)
                    simulated_snake_remained_alive = True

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

                    if simulated_snake_remained_alive:
                        survived_simulation_count += 1

                rollout_survival_rate = (
                    survived_simulation_count / completed_rollout_simulations
                    if completed_rollout_simulations > 0
                    else 0.0
                )
                combined_refined_score = base_heuristic_score + (rollout_survival_rate * 200.0)
                rollout_refined_scores.append((combined_refined_score, candidate_direction))

            rollout_refined_scores.sort(key=lambda scored_entry: scored_entry[0], reverse=True)
            selected_best_direction = rollout_refined_scores[0][1]

        return CliMoveDecision(move=selected_best_direction)


def create_cli_mcts_flask_application(mcts_agent: CliMonteCarloTreeSearchAgent) -> Flask:
    flask_application = Flask("Battlesnake CLI MCTS")

    @flask_application.get("/")
    def on_info_request():
        return mcts_agent.get_agent_info_payload()

    @flask_application.post("/start")
    def on_start_request():
        raw_payload = request.get_json()
        cli_game_state = CliGameState(**raw_payload)
        mcts_agent.handle_game_start(cli_game_state)
        return "ok"

    @flask_application.post("/move")
    def on_move_request():
        raw_payload = request.get_json()
        cli_game_state = CliGameState(**raw_payload)
        move_decision = mcts_agent.select_move(cli_game_state)
        return move_decision.model_dump()

    @flask_application.post("/end")
    def on_end_request():
        raw_payload = request.get_json()
        cli_game_state = CliGameState(**raw_payload)
        mcts_agent.handle_game_end(cli_game_state)
        return "ok"

    return flask_application


if __name__ == "__main__":
    server_port = int(os.environ.get("PORT", "8080"))
    if len(sys.argv) > 1:
        server_port = int(sys.argv[1])

    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    cli_mcts_agent = CliMonteCarloTreeSearchAgent()
    cli_flask_application = create_cli_mcts_flask_application(cli_mcts_agent)
    print(f"Running Battlesnake CLI MCTS at http://0.0.0.0:{server_port}")
    cli_flask_application.run(host="0.0.0.0", port=server_port, debug=False)
