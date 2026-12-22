import csv
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import hisss
import requests

SNAKE_ONE_ENDPOINT_URL = "http://localhost:8080"
SNAKE_TWO_ENDPOINT_URL = "http://localhost:8081"
STANDARD_BOARD_WIDTH = 11
STANDARD_BOARD_HEIGHT = 11
STANDARD_PLAYER_COUNT = 2
HTTP_REQUEST_TIMEOUT_SECONDS = 0.50

DEFAULT_LOG_RESULTS_CSV = os.environ.get("LOG_RESULTS_CSV", "1").strip() == "1"
DEFAULT_LOG_DIR = Path(
    os.environ.get("LOG_DIR", str(Path(__file__).parent.parent.resolve() / "logs"))
)
DEFAULT_RESULTS_CSV_PATH = os.environ.get("RESULTS_CSV_PATH", "").strip()

DIRECTION_STRING_TO_HISSS_ACTION: Dict[str, int] = {
    "up": hisss.UP,
    "down": hisss.DOWN,
    "left": hisss.LEFT,
    "right": hisss.RIGHT,
}


def resolve_results_csv_path() -> Path:
    if DEFAULT_RESULTS_CSV_PATH:
        return Path(DEFAULT_RESULTS_CSV_PATH)
    date_stamp = datetime.now().strftime("%Y%m%d")
    return DEFAULT_LOG_DIR / f"blackout_match_results_{date_stamp}.csv"


def append_match_result_csv(csv_path: Path, row: List[object]) -> None:
    headers = [
        "timestamp",
        "snake_1_name",
        "snake_1_url",
        "snake_2_name",
        "snake_2_url",
        "winner",
        "outcome",
        "turns",
        "snake_1_alive",
        "snake_1_elimination",
        "snake_1_avg_latency_ms",
        "snake_1_max_latency_ms",
        "snake_2_alive",
        "snake_2_elimination",
        "snake_2_avg_latency_ms",
        "snake_2_max_latency_ms",
        "duration_s",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if write_header:
            writer.writerow(headers)
        writer.writerow(row)


def format_elimination_cause(elimination_event: Any) -> str:
    if elimination_event is None:
        return "alive"
    cause = getattr(elimination_event, "cause", None)
    if cause is not None:
        return str(getattr(cause, "value", cause))
    return str(elimination_event)


def disambiguate_snake_names(
    raw_names: List[str], snake_endpoint_urls: List[str]
) -> List[str]:
    counts: Dict[str, int] = {}
    for name in raw_names:
        counts[name] = counts.get(name, 0) + 1

    final_names: List[str] = []
    for name, url in zip(raw_names, snake_endpoint_urls):
        if counts[name] > 1:
            port = urlparse(url).port
            suffix = f" [:{port}]" if port is not None else f" [{url}]"
            final_names.append(f"{name}{suffix}")
        else:
            final_names.append(name)
    return final_names


def create_two_player_eleven_by_eleven_blackout_configuration(
    snake_names: Optional[List[str]] = None,
):
    if hasattr(hisss, "restricted_duel_config"):
        blackout_game_configuration = hisss.restricted_duel_config()
    else:
        blackout_game_configuration = hisss.restricted_standard_config()
        for per_player_attribute_name in (
            "init_snake_len",
            "init_snake_pos",
            "init_snake_health",
            "init_snake_dir",
            "snake_colors",
        ):
            if hasattr(blackout_game_configuration, per_player_attribute_name):
                current_value = getattr(
                    blackout_game_configuration, per_player_attribute_name
                )
                if isinstance(current_value, list):
                    setattr(
                        blackout_game_configuration,
                        per_player_attribute_name,
                        current_value[:STANDARD_PLAYER_COUNT],
                    )
        for player_count_attribute_name in (
            "num_players",
            "num_snakes",
            "player_count",
        ):
            if hasattr(blackout_game_configuration, player_count_attribute_name):
                setattr(
                    blackout_game_configuration,
                    player_count_attribute_name,
                    STANDARD_PLAYER_COUNT,
                )

    blackout_game_configuration.all_actions_legal = True
    for width_attribute_name in ("w", "width", "board_width"):
        if hasattr(blackout_game_configuration, width_attribute_name):
            setattr(
                blackout_game_configuration, width_attribute_name, STANDARD_BOARD_WIDTH
            )
    for height_attribute_name in ("h", "height", "board_height"):
        if hasattr(blackout_game_configuration, height_attribute_name):
            setattr(
                blackout_game_configuration,
                height_attribute_name,
                STANDARD_BOARD_HEIGHT,
            )
    if snake_names:
        for names_attr in ("snake_names", "player_names", "names"):
            if hasattr(blackout_game_configuration, names_attr):
                setattr(blackout_game_configuration, names_attr, list(snake_names))
    return blackout_game_configuration


def fetch_snake_display_name(
    http_session: requests.Session, snake_endpoint_url: str, fallback_index: int
) -> str:
    try:
        info_response = http_session.get(
            f"{snake_endpoint_url}/",
            params={"kilab": "1"},
            timeout=HTTP_REQUEST_TIMEOUT_SECONDS * 4,
        )
        info_response.raise_for_status()
        payload = info_response.json()
        if isinstance(payload, dict):
            name = str(payload.get("name", "")).strip()
            if name:
                return name
        port = urlparse(snake_endpoint_url).port
        return f"Snake (port {port})" if port is not None else f"Snake #{fallback_index + 1}"
    except requests.RequestException as connection_error:
        raise RuntimeError(
            f"Snake server at {snake_endpoint_url} is not reachable: {connection_error}"
        ) from connection_error


def send_start_notification(
    http_session: requests.Session,
    snake_endpoint_url: str,
    initial_state_json_payload: str,
    snake_label: str,
) -> None:
    try:
        http_session.post(
            f"{snake_endpoint_url}/start",
            data=initial_state_json_payload,
            headers={"Content-Type": "application/json"},
            timeout=HTTP_REQUEST_TIMEOUT_SECONDS * 2,
        )
    except requests.RequestException as request_error:
        print(f"Warning: /start request failed for {snake_label}: {request_error}")


def request_snake_move_action(
    http_session: requests.Session,
    snake_endpoint_url: str,
    turn_state_json_payload: str,
    snake_label: str,
) -> Tuple[int, float]:
    request_started_timestamp = time.perf_counter()
    try:
        move_response = http_session.post(
            f"{snake_endpoint_url}/move",
            data=turn_state_json_payload,
            headers={"Content-Type": "application/json"},
            timeout=HTTP_REQUEST_TIMEOUT_SECONDS,
        )
        move_response.raise_for_status()
        response_payload = move_response.json()
        chosen_direction_string = str(response_payload.get("move", "up")).lower()
        elapsed_milliseconds = (
            time.perf_counter() - request_started_timestamp
        ) * 1000.0
        if chosen_direction_string in DIRECTION_STRING_TO_HISSS_ACTION:
            return (
                DIRECTION_STRING_TO_HISSS_ACTION[chosen_direction_string],
                elapsed_milliseconds,
            )
        print(
            f"Warning: {snake_label} returned invalid move "
            f"'{chosen_direction_string}'; falling back to 'up'."
        )
        return hisss.UP, elapsed_milliseconds
    except (requests.RequestException, ValueError) as request_error:
        elapsed_milliseconds = (
            time.perf_counter() - request_started_timestamp
        ) * 1000.0
        print(
            f"Warning: {snake_label} /move error ({request_error}); falling back to 'up'."
        )
        return hisss.UP, elapsed_milliseconds


def send_end_notification(
    http_session: requests.Session,
    snake_endpoint_url: str,
    final_state_json_payload: str,
    snake_label: str,
) -> None:
    try:
        http_session.post(
            f"{snake_endpoint_url}/end",
            data=final_state_json_payload,
            headers={"Content-Type": "application/json"},
            timeout=HTTP_REQUEST_TIMEOUT_SECONDS * 2,
        )
    except requests.RequestException as request_error:
        print(f"Warning: /end request failed for {snake_label}: {request_error}")


def run_blackout_http_match(snake_endpoint_urls: List[str]) -> None:
    match_started = time.perf_counter()
    http_session = requests.Session()
    raw_names = [
        fetch_snake_display_name(http_session, url, idx)
        for idx, url in enumerate(snake_endpoint_urls)
    ]
    snake_names = disambiguate_snake_names(raw_names, snake_endpoint_urls)
    print(f"Matchup: {snake_names[0]} ({snake_endpoint_urls[0]}) vs. {snake_names[1]} ({snake_endpoint_urls[1]})")

    blackout_game_configuration = create_two_player_eleven_by_eleven_blackout_configuration(
        snake_names=snake_names
    )
    blackout_environment = hisss.BattleSnakeGame(blackout_game_configuration)

    for player_index, snake_endpoint_url in enumerate(snake_endpoint_urls):
        initial_state_json_payload = hisss.to_battlesnake_json(
            blackout_environment, player_index
        )
        send_start_notification(
            http_session,
            snake_endpoint_url,
            initial_state_json_payload,
            snake_names[player_index],
        )

    blackout_environment.render()
    latency_history_by_player: Dict[int, List[float]] = {
        player_index: [] for player_index in range(len(snake_endpoint_urls))
    }

    while not blackout_environment.is_terminal():
        selected_actions_for_turn: List[int] = []
        for player_index, snake_endpoint_url in enumerate(snake_endpoint_urls):
            if not blackout_environment.is_player_at_turn(player_index):
                continue
            turn_state_json_payload = hisss.to_battlesnake_json(
                blackout_environment,
                player_index,
                include_eliminated=True,
            )
            chosen_hisss_action, elapsed_milliseconds = request_snake_move_action(
                http_session,
                snake_endpoint_url,
                turn_state_json_payload,
                snake_names[player_index],
            )
            latency_history_by_player[player_index].append(elapsed_milliseconds)
            selected_actions_for_turn.append(chosen_hisss_action)

        blackout_environment.step(actions=tuple(selected_actions_for_turn))
        blackout_environment.render()

    for player_index, snake_endpoint_url in enumerate(snake_endpoint_urls):
        final_state_json_payload = hisss.to_battlesnake_json(
            blackout_environment,
            player_index,
            include_eliminated=True,
        )
        send_end_notification(
            http_session,
            snake_endpoint_url,
            final_state_json_payload,
            snake_names[player_index],
        )

    elimination_events_by_player = blackout_environment.get_state().elimination_events or {}
    for player_index, snake_name in enumerate(snake_names):
        if player_index in elimination_events_by_player:
            print(f"{snake_name}: {elimination_events_by_player[player_index]}")

    alive_indices = list(blackout_environment.players_alive())
    alive_names = [snake_names[i] for i in alive_indices if i < len(snake_names)]
    if len(alive_indices) == 1:
        winner_name = snake_names[alive_indices[0]]
        outcome = f"win_snake_{alive_indices[0] + 1}"
    else:
        winner_name = "draw"
        outcome = "draw"

    print(f"\nWinner: {winner_name} | Alive at end: {alive_names}")

    avg_latencies: List[float] = []
    max_latencies: List[float] = []
    for player_index, snake_name in enumerate(snake_names):
        player_latencies = latency_history_by_player[player_index]
        avg_ms = sum(player_latencies) / len(player_latencies) if player_latencies else 0.0
        max_ms = max(player_latencies) if player_latencies else 0.0
        avg_latencies.append(avg_ms)
        max_latencies.append(max_ms)
        print(
            f"{snake_name} latency: "
            f"avg={avg_ms:.2f}ms, max={max_ms:.2f}ms, turns={len(player_latencies)}"
        )

    if DEFAULT_LOG_RESULTS_CSV:
        total_turns = max((len(v) for v in latency_history_by_player.values()), default=0)
        duration_s = time.perf_counter() - match_started
        csv_path = resolve_results_csv_path()
        append_match_result_csv(
            csv_path,
            [
                datetime.now().isoformat(timespec="seconds"),
                snake_names[0],
                snake_endpoint_urls[0],
                snake_names[1],
                snake_endpoint_urls[1],
                winner_name,
                outcome,
                total_turns,
                0 in alive_indices,
                format_elimination_cause(elimination_events_by_player.get(0)),
                round(avg_latencies[0], 3),
                round(max_latencies[0], 3),
                1 in alive_indices,
                format_elimination_cause(elimination_events_by_player.get(1)),
                round(avg_latencies[1], 3),
                round(max_latencies[1], 3),
                round(duration_s, 3),
            ],
        )
        print(f"Match result logged -> {csv_path}")


if __name__ == "__main__":
    configured_snake_endpoints = [SNAKE_ONE_ENDPOINT_URL, SNAKE_TWO_ENDPOINT_URL]
    if len(sys.argv) == 3:
        configured_snake_endpoints = [
            f"http://localhost:{sys.argv[1]}",
            f"http://localhost:{sys.argv[2]}",
        ]
    run_blackout_http_match(configured_snake_endpoints)
