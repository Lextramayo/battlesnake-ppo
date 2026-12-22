import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import requests


PRIMARY_SNAKE_PORT = 8080
OPPONENT_SNAKE_PORT = 8081
PRIMARY_ENVIRONMENT_VARIABLE_NAME = "PRIMARY_TYPE"
OPPONENT_ENVIRONMENT_VARIABLE_NAME = "OPPONENT_TYPE"

SNAKE_TYPE_TO_SCRIPT: Dict[str, str] = {
    "random": "snake_random.py",
    "mcts": "snake_blackout_mcts.py",
    "ismcts": "snake_blackout_ismcts.py",
    "uncertainty_uct": "snake_blackout_uncertainty_uct.py",
    "uncertainty": "snake_blackout_uncertainty_uct.py",
    "food_decay": "snake_blackout_food_decay.py",
    "combined": "snake_blackout_combined.py",
}

DEFAULT_RANDOM_OPPONENT_POOL = (
    "random",
    "mcts",
    "ismcts",
    "uncertainty_uct",
    "food_decay",
    "combined",
)
VALID_OPPONENT_CHOICES = tuple(SNAKE_TYPE_TO_SCRIPT.keys())
SERVER_STARTUP_TIMEOUT_SECONDS = 10.0


def determine_primary_snake_type() -> str:
    configured_primary_value = (
        os.environ.get(PRIMARY_ENVIRONMENT_VARIABLE_NAME, "mcts").strip().lower()
    )
    if configured_primary_value in SNAKE_TYPE_TO_SCRIPT:
        return configured_primary_value
    raise ValueError(
        f"Invalid {PRIMARY_ENVIRONMENT_VARIABLE_NAME}='{configured_primary_value}'. "
        f"Expected one of: {', '.join(VALID_OPPONENT_CHOICES)}."
    )


def determine_opponent_snake_type() -> str:
    configured_opponent_value = (
        os.environ.get(OPPONENT_ENVIRONMENT_VARIABLE_NAME, "").strip().lower()
    )
    if not configured_opponent_value:
        return random.choice(DEFAULT_RANDOM_OPPONENT_POOL)
    if configured_opponent_value in SNAKE_TYPE_TO_SCRIPT:
        return configured_opponent_value
    raise ValueError(
        f"Invalid {OPPONENT_ENVIRONMENT_VARIABLE_NAME}='{configured_opponent_value}'. "
        f"Expected one of: {', '.join(VALID_OPPONENT_CHOICES)}."
    )


def build_opponent_script_filename(opponent_snake_type: str) -> str:
    return SNAKE_TYPE_TO_SCRIPT[opponent_snake_type]


def resolve_snake_script_path(blackout_directory: Path, snake_type: str) -> Path:
    filename = build_opponent_script_filename(snake_type)
    local_candidate = blackout_directory / filename
    if local_candidate.exists():
        return local_candidate
    parent_candidate = blackout_directory.parent / filename
    if parent_candidate.exists():
        return parent_candidate
    raise FileNotFoundError(
        f"Could not find '{filename}' in '{blackout_directory}' or '{blackout_directory.parent}'."
    )


def start_snake_subprocess(script_path: Path, listen_port: int) -> subprocess.Popen:
    subprocess_environment: Dict[str, str] = {**os.environ, "PORT": str(listen_port)}
    return subprocess.Popen(
        [sys.executable, str(script_path)],
        env=subprocess_environment,
    )


def wait_until_snake_servers_are_ready(
    snake_processes: List[subprocess.Popen],
    snake_ports: List[int],
) -> None:
    startup_deadline_timestamp = time.monotonic() + SERVER_STARTUP_TIMEOUT_SECONDS
    pending_ports = set(snake_ports)

    while pending_ports and time.monotonic() < startup_deadline_timestamp:
        for snake_process in snake_processes:
            if snake_process.poll() is not None:
                raise RuntimeError(
                    f"Snake subprocess exited prematurely with code {snake_process.returncode}."
                )

        for snake_port in list(pending_ports):
            try:
                health_response = requests.get(
                    f"http://localhost:{snake_port}/",
                    timeout=0.5,
                )
                if health_response.status_code == 200:
                    pending_ports.remove(snake_port)
            except requests.RequestException:
                pass

        if pending_ports:
            time.sleep(0.2)

    if pending_ports:
        raise TimeoutError(
            f"Timed out waiting for snake servers on ports: {sorted(pending_ports)}"
        )


def stop_snake_subprocesses(snake_processes: List[subprocess.Popen]) -> None:
    for snake_process in snake_processes:
        if snake_process.poll() is None:
            snake_process.terminate()
    for snake_process in snake_processes:
        if snake_process.poll() is None:
            try:
                snake_process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                snake_process.kill()
                snake_process.wait()


def run_quick_blackout_test() -> None:
    script_directory = Path(__file__).parent.resolve()
    os.chdir(script_directory)

    selected_primary_type = determine_primary_snake_type()
    selected_opponent_type = determine_opponent_snake_type()
    primary_snake_script_path = resolve_snake_script_path(
        script_directory, selected_primary_type
    )
    opponent_snake_script_path = resolve_snake_script_path(
        script_directory, selected_opponent_type
    )
    blackout_runner_script_path = script_directory / "run_blackout_hisss.py"

    print(
        f"Starting {primary_snake_script_path.name} ({selected_primary_type}) "
        f"on port {PRIMARY_SNAKE_PORT}"
    )
    print(
        f"Starting {opponent_snake_script_path.name} ({selected_opponent_type}) "
        f"on port {OPPONENT_SNAKE_PORT}"
    )

    started_snake_processes: List[subprocess.Popen] = []
    try:
        started_snake_processes.append(
            start_snake_subprocess(primary_snake_script_path, PRIMARY_SNAKE_PORT)
        )
        started_snake_processes.append(
            start_snake_subprocess(opponent_snake_script_path, OPPONENT_SNAKE_PORT)
        )
        wait_until_snake_servers_are_ready(
            started_snake_processes,
            [PRIMARY_SNAKE_PORT, OPPONENT_SNAKE_PORT],
        )
        subprocess.run([sys.executable, str(blackout_runner_script_path)], check=False)
    finally:
        print("\nShutting down Blackout test snake processes...")
        stop_snake_subprocesses(started_snake_processes)


if __name__ == "__main__":
    run_quick_blackout_test()
