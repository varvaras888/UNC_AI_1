"""Build the portable research viewer from project exports. No live server needed."""
from pathlib import Path
import csv
import json

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
FILES = ("age_rank_map", "methods", "contrasts", "rank_distance", "sensitivity/contrasts")


def build():
    data = {}
    for file in FILES:
        with (LAB/"research"/(file+".csv")).open(encoding="utf-8-sig", newline="") as f:
            data[file] = list(csv.DictReader(f))
    steps = []
    for block in (HERE/"speech.md").read_text(encoding="utf-8-sig").strip().split("\n\n"):
        label, notes = block.split("\n", 1)
        time, title = label.removeprefix("# ").split(" | ")
        steps.append([time, title, notes])
    if len(steps) != 17:
        raise ValueError("Expected 17 steps")
    data["steps"] = steps
    template = (HERE/"viewer.html").read_text(encoding="utf-8-sig")
    return template.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False).replace("</","<\\/"))


if __name__ == "__main__":
    (HERE/"index.html").write_text(build(), encoding="utf-8")
