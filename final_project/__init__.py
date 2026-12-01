"""Final project foundations: three agents, multiplayer games, full and hidden boards.

See final_project/README.md.
"""
import os as _os
import sys as _sys

# Nothing in final_project uses TensorFlow, but if it is installed, the tensorboard
# package (imported by stable-baselines3) loads it in every training process, which
# costs a lot of RAM and prints the "oneDNN custom operations" lines. Blocking the
# import makes tensorboard fall back to its built-in stub; logging still works.
# Set FINAL_PROJECT_ALLOW_TF=1 to turn this off.
if not _os.environ.get("FINAL_PROJECT_ALLOW_TF") and "tensorflow" not in _sys.modules:
    _sys.modules["tensorflow"] = None
