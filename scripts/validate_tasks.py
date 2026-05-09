"""Validate that every Tasks.json file in docs/prd/ has ≥200 unique tasks."""
import json
import sys
from pathlib import Path


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    prd_dir = repo / "docs" / "prd"
    failures: list[str] = []

    for path in sorted(prd_dir.glob("*_Tasks.json")):
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
        tasks = data["tasks"]
        titles = [t["title"] for t in tasks]
        descs = [t["description"] for t in tasks]
        ids = [t["id"] for t in tasks]

        n = len(tasks)
        ut, ud, ui = len(set(titles)), len(set(descs)), len(set(ids))
        ok = n >= 200 and ut == n and ud == n and ui == n
        marker = "OK " if ok else "FAIL"
        print(f"[{marker}] {path.name}: {n} tasks | titles={ut} descs={ud} ids={ui}")
        if not ok:
            failures.append(path.name)

    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
