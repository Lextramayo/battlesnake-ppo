import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List

import requests

SNAKE_ONE_ENDPOINT_URL = "http://localhost:8080"
SNAKE_TWO_ENDPOINT_URL = "http://localhost:8081"
STANDARD_BOARD_WIDTH = 11
STANDARD_BOARD_HEIGHT = 11
HTTP_CHECK_TIMEOUT_SECONDS = 2.0


def resolve_battlesnake_cli_executable_path() -> str:
    script_directory = Path(__file__).parent.resolve()
    local_binary_path = script_directory / "battlesnake" / "battlesnake"
    if local_binary_path.exists():
        return str(local_binary_path)
    system_binary_path = shutil.which("battlesnake")
    if system_binary_path is not None:
        return system_binary_path
    raise FileNotFoundError(
        "Could not find 'battlesnake/battlesnake' next to this script or 'battlesnake' on PATH."
    )


def verify_snake_server_is_reachable(snake_endpoint_url: str) -> None:
    try:
        info_response = requests.get(
            f"{snake_endpoint_url}/",
            timeout=HTTP_CHECK_TIMEOUT_SECONDS,
        )
        info_response.raise_for_status()
    except requests.RequestException as connection_error:
        raise RuntimeError(
            f"Snake server at {snake_endpoint_url} is not reachable: {connection_error}"
        ) from connection_error


def run_battlesnake_cli_match(snake_endpoint_urls: List[str]) -> None:
    os.chdir(Path(__file__).parent.resolve())
    for snake_endpoint_url in snake_endpoint_urls:
        verify_snake_server_is_reachable(snake_endpoint_url)

    battlesnake_cli_executable = resolve_battlesnake_cli_executable_path()
    cli_command = [
        battlesnake_cli_executable,
        "play",
        "-W",
        str(STANDARD_BOARD_WIDTH),
        "-H",
        str(STANDARD_BOARD_HEIGHT),
        "-v",
        "--name",
        "snake_8080",
        "--url",
        snake_endpoint_urls[0],
        "--name",
        "snake_8081",
        "--url",
        snake_endpoint_urls[1],
    ]
    subprocess.run(cli_command, check=False)


if __name__ == "__main__":
    configured_snake_endpoints = [SNAKE_ONE_ENDPOINT_URL, SNAKE_TWO_ENDPOINT_URL]
    if len(sys.argv) == 3:
        configured_snake_endpoints = [
            f"http://localhost:{sys.argv[1]}",
            f"http://localhost:{sys.argv[2]}",
        ]
    run_battlesnake_cli_match(configured_snake_endpoints)
