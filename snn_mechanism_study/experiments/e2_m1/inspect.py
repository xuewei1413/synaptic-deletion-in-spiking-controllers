"""Read-only progress including effective worker status after an interruption."""

import argparse
import json
from pathlib import Path

from .run import status


def describe(root):
    value = status(Path(root).resolve())
    return {"run_directory": str(Path(root).resolve()), "recorded_status": value["status"],
            "status": value["effective_status"], "worker_alive": value["worker_alive"],
            "completed_snapshots": value["completed_snapshots"], "planned_snapshots": value["planned_snapshots"],
            "completed_branches": value["completed_branches"], "planned_branches": value["planned_branches"],
            "current": value["current"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(describe(parser.parse_args().directory), ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
