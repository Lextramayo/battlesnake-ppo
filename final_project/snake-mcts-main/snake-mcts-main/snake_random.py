import logging
import os
import random
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

from flask import Flask, request


CARDINAL_DIRECTION_DELTAS: Dict[str, Tuple[int, int]] = {
    "up": (0, 1),
    "right": (1, 0),
    "down": (0, -1),
    "left": (-1, 0),
}


def is_raw_coordinate_within_board_bounds(
    coordinate_mapping: Optional[Dict[str, Any]],
    board_width: int,
    board_height: int,
) -> bool:
    if coordinate_mapping is None:
        return False
    coordinate_x = coordinate_mapping.get("x")
    coordinate_y = coordinate_mapping.get("y")
    if coordinate_x is None or coordinate_y is None:
        return False
    return 0 <= int(coordinate_x) < board_width and 0 <= int(coordinate_y) < board_height


def extract_occupied_obstacle_coordinates_for_random_agent(
    raw_game_state: Dict[str, Any],
) -> Set[Tuple[int, int]]:
    board_data = raw_game_state["board"]
    board_width = int(board_data["width"])
    board_height = int(board_data["height"])
    own_snake_data = raw_game_state["you"]
    own_snake_identifier = own_snake_data["id"]
    own_snake_health = own_snake_data.get("health", 100)

    occupied_obstacle_coordinates: Set[Tuple[int, int]] = set()
    for snake_data in board_data["snakes"]:
        visible_body_segments = [
            segment
            for segment in snake_data.get("body", [])
            if is_raw_coordinate_within_board_bounds(segment, board_width, board_height)
        ]
        if not visible_body_segments:
            continue

        if snake_data["id"] == own_snake_identifier:
            for segment in visible_body_segments[:-1]:
                occupied_obstacle_coordinates.add((int(segment["x"]), int(segment["y"])))
            own_snake_just_ate_or_is_short = (
                own_snake_health == 100 or len(visible_body_segments) <= 2
            )
            if own_snake_just_ate_or_is_short:
                own_tail_segment = visible_body_segments[-1]
                occupied_obstacle_coordinates.add(
                    (int(own_tail_segment["x"]), int(own_tail_segment["y"]))
                )
        else:
            for segment in visible_body_segments:
                occupied_obstacle_coordinates.add((int(segment["x"]), int(segment["y"])))

    return occupied_obstacle_coordinates


class SimpleRandomSnakeAgent:
    def get_agent_info_payload(self, include_name: bool = False) -> Dict[str, str]:
        agent_info_payload: Dict[str, str] = {
            "apiversion": "1",
            "author": "BattlesnakeResearch",
            "color": "#32CD32",
            "head": "default",
            "tail": "default",
        }
        if include_name:
            agent_info_payload["name"] = "Simple Random Baseline"
        return agent_info_payload

    def handle_game_start(self, raw_game_state: Dict[str, Any]) -> None:
        return None

    def handle_game_end(self, raw_game_state: Dict[str, Any]) -> None:
        return None

    def select_move(self, raw_game_state: Dict[str, Any]) -> Dict[str, str]:
        board_data = raw_game_state["board"]
        board_width = int(board_data["width"])
        board_height = int(board_data["height"])
        own_head_mapping = raw_game_state["you"]["head"]
        own_head_x = int(own_head_mapping["x"])
        own_head_y = int(own_head_mapping["y"])

        occupied_obstacle_coordinates = extract_occupied_obstacle_coordinates_for_random_agent(
            raw_game_state
        )

        safe_candidate_directions: List[str] = []
        for direction_name, (delta_x, delta_y) in CARDINAL_DIRECTION_DELTAS.items():
            candidate_x = own_head_x + delta_x
            candidate_y = own_head_y + delta_y
            if not (0 <= candidate_x < board_width and 0 <= candidate_y < board_height):
                continue
            if (candidate_x, candidate_y) in occupied_obstacle_coordinates:
                continue
            safe_candidate_directions.append(direction_name)

        chosen_direction = (
            random.choice(safe_candidate_directions) if safe_candidate_directions else "up"
        )
        return {"move": chosen_direction}


def create_random_snake_flask_application(random_agent: SimpleRandomSnakeAgent) -> Flask:
    flask_application = Flask("Simple Random Battlesnake")

    @flask_application.get("/")
    def on_info_request():
        include_name = "kilab" in request.args
        return random_agent.get_agent_info_payload(include_name=include_name)

    @flask_application.post("/start")
    def on_start_request():
        raw_payload = request.get_json()
        random_agent.handle_game_start(raw_payload)
        return "ok"

    @flask_application.post("/move")
    def on_move_request():
        raw_payload = request.get_json()
        return random_agent.select_move(raw_payload)

    @flask_application.post("/end")
    def on_end_request():
        raw_payload = request.get_json()
        random_agent.handle_game_end(raw_payload)
        return "ok"

    return flask_application


if __name__ == "__main__":
    server_port = int(os.environ.get("PORT", "8081"))
    if len(sys.argv) > 1:
        server_port = int(sys.argv[1])

    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    simple_random_agent = SimpleRandomSnakeAgent()
    random_flask_application = create_random_snake_flask_application(simple_random_agent)
    print(f"Running Simple Random Baseline at http://0.0.0.0:{server_port}")
    random_flask_application.run(host="0.0.0.0", port=server_port, debug=False)
