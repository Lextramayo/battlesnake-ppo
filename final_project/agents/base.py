"""The common agent interface and registry.

Every agent, old or new, is used the same way:

    agent = make_agent("mcts", budget_ms=300)
    agent.start(request)              # once per game
    move = agent.move(request)        # "up" / "down" / "left" / "right"
    agent.end(request)                # once per game

``request`` is a Battlesnake /move JSON. On the partially observable board it
is already masked (see core.visibility), so an agent never sees more than it
should. The simulator, the evaluator and the HTTP server all go through this
interface, so a new agent only needs to subclass ``Agent`` and register a
factory with ``@register("name")``.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Callable, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[2]    # starter-snake-python-main


class Agent:
    name = "agent"
    color = "#888888"
    # Agents that keep per-game state (memory, trees) should reset it in start().

    def info(self) -> dict:
        return {"apiversion": "1", "author": "Lexine", "color": self.color,
                "head": "default", "tail": "default"}

    def start(self, request: dict) -> None:
        pass

    def move(self, request: dict) -> str:
        raise NotImplementedError

    def end(self, request: dict) -> None:
        pass

    def __repr__(self):
        return f"<{type(self).__name__} {self.name}>"


_REGISTRY: Dict[str, Callable[..., Agent]] = {}
_DESCRIPTIONS: Dict[str, str] = {}


def register(name: str, description: str = ""):
    def wrap(factory):
        _REGISTRY[name] = factory
        _DESCRIPTIONS[name] = description or (factory.__doc__ or "").strip().split("\n")[0]
        return factory
    return wrap


def available() -> Dict[str, str]:
    _load_builtin()
    return dict(sorted(_DESCRIPTIONS.items()))


def make_agent(spec: str, **kwargs) -> Agent:
    """Create an agent from ``"name"`` or ``"name:key=value,key=value"``.

    Values are converted to int/float/bool when they look like one, e.g.
    ``"mcts:budget_ms=200,rollout_depth=8"``.
    """
    _load_builtin()
    name, _, args = spec.partition(":")
    for part in filter(None, args.split(",")):
        key, _, value = part.partition("=")
        kwargs[key.strip()] = _convert(value.strip())
    if name not in _REGISTRY:
        raise KeyError(f"Unknown agent '{name}'. Available: {', '.join(sorted(_REGISTRY))}")
    label = kwargs.pop("label", spec)
    agent = _REGISTRY[name](**kwargs)
    agent.name = label
    return agent


def _convert(value: str):
    if value.lower() in ("true", "false"):
        return value.lower() == "true"
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    return value


def _load_builtin():
    # Importing the modules runs their @register decorators.
    from . import baselines, mcts_agent, legacy, dqn_agent, ppo_agent, http_agent  # noqa: F401


def load_module_from_folder(folder: str, filename: str, alias: str):
    """Import ``filename`` from one of the numbered exercise folders.

    The exercise folders reuse module names (main.py, settings.py,
    step_0_state_attributes.py ...), so each is loaded under a unique alias
    and its sibling modules are removed from ``sys.modules`` afterwards. That
    way the rule bot's ``step_0_state_attributes`` and the CNN's one never
    shadow each other. Third-party packages (torch, numpy) are left alone.
    """
    if alias in sys.modules:
        return sys.modules[alias]
    folder_path = (PROJECT_ROOT / folder).resolve()
    path = folder_path / filename
    if not path.exists():
        raise FileNotFoundError(path)
    before = set(sys.modules)
    sys.path.insert(0, str(folder_path))
    cwd = os.getcwd()
    try:
        os.chdir(folder_path)    # some exercise code uses relative paths (models/, results/)
        spec = importlib.util.spec_from_file_location(alias, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[alias] = module
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(alias, None)
        raise
    finally:
        os.chdir(cwd)
        sys.path.remove(str(folder_path))
        for name in set(sys.modules) - before - {alias}:
            mod_file = getattr(sys.modules[name], "__file__", None) or ""
            if mod_file and Path(mod_file).resolve().parent == folder_path:
                del sys.modules[name]
    return module
