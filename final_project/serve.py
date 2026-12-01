"""Serve any registered agent over the Battlesnake HTTP API.

    python -m final_project.serve --agent mcts --port 8000
    python -m final_project.serve --agent "mcts:budget_ms=350" --port 8001 --radius blackout

Then, e.g. on Windows:
    .\\battlesnake\\battlesnake.exe play -W 11 -H 11 --name me --url http://127.0.0.1:8000 \\
        --name rule --url http://127.0.0.1:8002 --browser

``--radius`` makes the agent practise the hidden board even when the server
sends the full board: each request is masked to the snake's view before the
agent sees it. If the course's fog server already sends partial boards in our
format they pass through unchanged (see core.visibility.from_external).

Each game gets its own agent instance (created on /start), so agents with
memory or search trees can play several games at once.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .agents.base import make_agent
from .core.board import safe_moves
from .core.visibility import Visibility, from_external


def build_server(spec: str, port: int, visibility: Visibility, host: str = "0.0.0.0", verbose: bool = False):
    games = {}
    lock = threading.Lock()
    info_agent = make_agent(spec)

    def agent_for(request, create=True):
        gid = request.get("game", {}).get("id", "unknown") + ":" + request.get("you", {}).get("id", "")
        with lock:
            if gid not in games and create:
                games[gid] = make_agent(spec)
            return gid, games.get(gid)

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, data, status=200):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Server", "battlesnake/final_project")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._reply(info_agent.info())

        def do_POST(self):
            try:
                request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except ValueError:
                return self._reply({"error": "bad json"}, 400)
            if self.path == "/start":
                _, agent = agent_for(request)
                agent.start(from_external(request, visibility))
                return self._reply({})
            if self.path == "/move":
                t0 = time.perf_counter()
                _, agent = agent_for(request)
                view = from_external(request, visibility)
                try:
                    move = agent.move(view)
                except Exception:
                    traceback.print_exc()
                    move = (safe_moves(view) or ["up"])[0]
                if verbose:
                    print(f"turn {request.get('turn')}: {move} ({(time.perf_counter() - t0) * 1000:.0f} ms)", flush=True)
                return self._reply({"move": move})
            if self.path == "/end":
                gid, agent = agent_for(request, create=False)
                if agent:
                    agent.end(from_external(request, visibility))
                    with lock:
                        games.pop(gid, None)
                return self._reply({})
            self._reply({}, 404)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer((host, port), Handler)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agent", default="mcts")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--radius", default="full", help="full, or a view radius to mask incoming boards")
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args(argv)
    server = build_server(a.agent, a.port, Visibility.parse(a.radius), a.host, a.verbose)
    print(f"Serving '{a.agent}' ({Visibility.parse(a.radius).label} board) on http://{a.host}:{a.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
