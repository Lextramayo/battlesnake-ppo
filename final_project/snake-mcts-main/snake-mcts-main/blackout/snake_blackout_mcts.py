import logging
import os
import random
import sys
import time
from collections import deque
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple, Union

from flask import Flask, request
from pydantic import BaseModel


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


class BlackoutMonteCarloTreeSearchAgent:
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
        self.persistent_food_coordinates_by_game_id: Dict[str, Set[Tuple[int, int]]] = {}

    def get_agent_info_payload(self, include_name: bool = False) -> Dict[str, str]:
        agent_info_payload: Dict[str, str] = {
            "apiversion": "1",
            "author": "BattlesnakeResearch",
            "color": "#00FF66",
            "head": "default",
            "tail": "default",
        }
        if include_name:
            agent_info_payload["name"] = "Blackout MCTS Baseline"
        return agent_info_payload

    def handle_game_start(self, blackout_game_state: BlackoutGameState) -> None:
        self.persistent_food_coordinates_by_game_id[blackout_game_state.game.id] = set()

    def handle_game_end(self, blackout_game_state: BlackoutGameState) -> None:
        if blackout_game_state.game.id in self.persistent_food_coordinates_by_game_id:
            del self.persistent_food_coordinates_by_game_id[blackout_game_state.game.id]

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
        move_selection_started_timestamp = time.time()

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
                    simulated_head_coordinate = BlackoutBoardCoordinate(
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

        return BlackoutMoveDecision(move=selected_best_direction)


def create_blackout_mcts_flask_application(
    blackout_mcts_agent: BlackoutMonteCarloTreeSearchAgent,
) -> Flask:
    flask_application = Flask("Battlesnake Blackout MCTS")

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
    print(f"Running Battlesnake Blackout MCTS at http://0.0.0.0:{server_port}")
    blackout_flask_application.run(host="0.0.0.0", port=server_port, debug=False)
