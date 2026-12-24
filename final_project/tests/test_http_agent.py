"""Tests for the http agent that plays outside Battlesnake servers (e.g. the MCTS team's)."""
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from final_project.agents import make_agent
from final_project.agents.http_agent import to_hisss
from final_project.core.engine import GameState
from final_project.core.visibility import Visibility, observe


def _game(seed=3):
    import random
    random.seed(seed)
    return GameState.new_game(["a", "b", "c", "d"])


class TestToHisss(unittest.TestCase):
    def test_full_board_fields(self):
        g = _game()
        req = to_hisss(g.to_request(g.snakes[0].id), {}, {})
        s = req["game"]["ruleset"]["settings"]
        self.assertIn("royale", s)
        self.assertIn("squad", s)
        self.assertIsNone(s["viewRadius"])
        self.assertTrue(all("spawn_turn" in f for f in req["board"]["food"]))
        self.assertEqual(len(req["board"]["snakes"]), 4)
        self.assertEqual(req["you"]["customizations"]["color"], "#888888")   # official format
        rgb = to_hisss(g.to_request(g.snakes[0].id), {}, {}, color="rgb")
        self.assertEqual(rgb["you"]["customizations"]["color"], [136, 136, 136])

    def test_blackout_colors_are_rgb_lists(self):
        g = _game()
        me = g.snakes[0].id
        known = {s.id: s.name for s in g.snakes}
        req = to_hisss(observe(g.to_request(me), Visibility.parse("blackout")), {}, known)
        for s in req["board"]["snakes"]:
            self.assertIsInstance(s["customizations"]["color"], list)

    def test_blackout_placeholders(self):
        g = _game()
        me = g.snakes[0].id
        vis = Visibility.parse("blackout")
        known = {s.id: s.name for s in g.snakes}          # all snakes seen at some point
        req = to_hisss(observe(g.to_request(me), vis), {}, known)
        self.assertEqual(req["game"]["ruleset"]["settings"]["viewRadius"], 5)
        self.assertNotIn("visibility", req["board"])
        self.assertEqual(len(req["board"]["snakes"]), 4)   # hidden ones kept as placeholders
        for s in req["board"]["snakes"]:
            if s["head"] == {"x": -1, "y": -1}:
                self.assertEqual(s["body"][0], {"x": -1, "y": -1})
        self.assertEqual(req["you"]["id"], me)

    def test_spawn_turn_remembered(self):
        g = _game()
        spawn = {}
        to_hisss(g.to_request(g.snakes[0].id), spawn, {})
        req = g.to_request(g.snakes[0].id)
        req["turn"] = 7
        out = to_hisss(req, spawn, {})
        self.assertTrue(all(f["spawn_turn"] == 0 for f in out["board"]["food"]))


class _Handler(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.seen.append((self.path, body))
        out = json.dumps({"move": "left"}).encode() if self.path == "/move" else b"ok"
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


class TestHttpAgent(unittest.TestCase):
    def test_round_trip_and_timeout(self):
        server = HTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            agent = make_agent(f"http:url=http://127.0.0.1:{server.server_port}")
            g = _game()
            req = g.to_request(g.snakes[0].id)
            agent.start(req)
            self.assertEqual(agent.move(req), "left")
            agent.end(req)
            self.assertEqual([p for p, _ in _Handler.seen], ["/start", "/move", "/end"])
        finally:
            server.shutdown()
            server.server_close()
        dead = make_agent("http:url=http://127.0.0.1:9,timeout_ms=100")   # nothing listens there
        self.assertEqual(dead.move(req), "up")      # no answer: repeats last move (default up)


if __name__ == "__main__":
    unittest.main()
