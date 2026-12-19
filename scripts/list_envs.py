"""
Script to print all the available environments in Isaac Lab.
"""

import importlib
import pathlib
import pkgutil
import sys


def _walk_packages(path=None, prefix="", onerror=None):
    def seen(p, m={}):
        if p in m:
            return True
        m[p] = True
    for info in pkgutil.iter_modules(path, prefix):
        yield info
        if info.ispkg:
            try:
                __import__(info.name)
            except Exception:
                if onerror is not None:
                    onerror(info.name)
            else:
                new_path = getattr(sys.modules[info.name], "__path__", None) or []
                new_path = [p for p in new_path if not seen(p)]
                yield from _walk_packages(new_path, info.name + ".", onerror)


def import_packages():
    tasks_root = pathlib.Path(__file__).parent.parent / "source/agibot_tennis_lab/agibot_tennis_lab/tasks"
    sys.path.insert(0, str(tasks_root))
    try:
        for task_dir in tasks_root.iterdir():
            if not task_dir.is_dir() or task_dir.name.startswith("__"):
                continue
            robots_pkg = task_dir / "robots" / "__init__.py"
            if not robots_pkg.is_file():
                continue
            try:
                package = importlib.import_module(f"{task_dir.name}.robots")
            except ModuleNotFoundError:
                continue
            for _ in _walk_packages(package.__path__, package.__name__ + "."):
                pass
    finally:
        sys.path.pop(0)


import_packages()

import gymnasium as gym
from prettytable import PrettyTable


def main():
    table = PrettyTable(["S. No.", "Task Name", "Entry Point", "Config"])
    table.title = "Available Environments in Agibot Tennis Lab"
    table.align["Task Name"] = "l"
    table.align["Entry Point"] = "l"
    table.align["Config"] = "l"
    for i, spec in enumerate(sorted(gym.registry.values(), key=lambda x: x.id)):
        if "Agibot" in spec.id:
            table.add_row([i + 1, spec.id, spec.entry_point, spec.kwargs.get("env_cfg_entry_point", "N/A")])
    print(table)


if __name__ == "__main__":
    main()
