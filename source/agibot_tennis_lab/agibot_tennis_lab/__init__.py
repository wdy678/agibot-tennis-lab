"""Agibot A3 table-tennis training extension.

Isaac task registration is optional so MuJoCo environments and reference-data
tools remain importable from an ordinary Python process outside Isaac Sim.
"""

from importlib.util import find_spec


if find_spec("omni") is not None:
    # Register Gym environments when running inside the Isaac/Kit runtime.
    from .tasks import *  # noqa: F401,F403
