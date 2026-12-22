"""Prepare ID-matched, additive SkySpark point-tag updates from inference CSVs.

This tool does not connect to SkySpark. Run its generated Axon chunks in the
target SkySpark project's Code app after reviewing the plan and skipped rows.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SOURCE = BASE / "data" / "input" / "hsbc_miq (files for inferencing).csv"
RESULTS = BASE / "data" / "output" / "FINAL_RESULT_INFERENCE.csv"
SCHEMA = (
    BASE.parent
    / "Training the model"
    / "Dataset Preparation (sites)"
    / "Final_training_dataset (74 labels) (combined sites).csv"
)
REF = re.compile(r"^(@p:([A-Za-z][A-Za-z0-9]*):r:[0-9a-fA-F-]+)(?:\s|$)")
TAG = re.compile(r"^[a-z][A-Za-z0-9]*$")
FIELDS = ("haystackCur", "equipRef", "navName")


def read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path}: missing columns {sorted(required - set(reader.fieldnames or []))}")
        return list(reader)


def ref(value: str) -> tuple[str, str]:
    match = REF.match(value.strip())
    if not match:
        raise ValueError(f"Invalid SkySpark reference: {value!r}")
    return match.group(1), match.group(2)


def key(row: dict[str, str], legacy: bool = False) -> tuple[str, str, str]:
    values = []
    for field in FIELDS:
        value = (row[field] or "").strip()
        # The old notebook applies str() to pandas NaN before exporting.
        if legacy and value == "nan":
            value = ""
        values.append(value)
    return tuple(values)


def axon_string(value: str) -> str:
    # Axon supports string interpolation. Refuse values that could alter code.
    if any(char in value for char in ('"', "\\", "$", "\n", "\r")):
        raise ValueError(f"Cannot safely encode Axon string: {value!r}")
    return json.dumps(value, ensure_ascii=False)


def archetype_marker(name: str) -> str:
    if not TAG.fullmatch(name):
        raise ValueError(f"Invalid archetype name: {name!r}")
    return "mlArch" + name[0].upper() + name[1:]


def build_plan(source: Path, results: Path, schema: Path) -> tuple[list[dict], list[dict], str]:
    src = read_csv(source, {"id", *FIELDS})
    out = read_csv(results, {*FIELDS, "labels", "archtype"})
    with schema.open("r", encoding="utf-8-sig", newline="") as handle:
        columns = next(csv.reader(handle))
    allowed = set(columns[1:])
    if not allowed or columns[0] != "bmspoint":
        raise ValueError("Unexpected training label schema")

    by_id: dict[str, dict[str, str]] = {}
    by_key: dict[tuple[str, str, str], dict[str, str]] = {}
    projects = set()
    for row in src:
        point_id, project = ref(row["id"])
        projects.add(project)
        if point_id in by_id or key(row) in by_key:
            raise ValueError("Source export contains duplicate IDs or point identities")
        by_id[point_id] = row
        by_key[key(row)] = row
    if len(projects) != 1:
        raise ValueError(f"Expected one SkySpark project, got {sorted(projects)}")

    plan: list[dict] = []
    skipped: list[dict] = []
    seen_ids = set()
    for index, row in enumerate(out, start=2):
        if "id" in row:
            point_id, _ = ref(row["id"])
            source_row = by_id.get(point_id)
            if source_row is None or key(source_row) != key(row, legacy=True):
                raise ValueError(f"Result row {index}: ID or point identity does not match source")
        else:
            source_row = by_key.get(key(row, legacy=True))
            if source_row is None:
                raise ValueError(f"Result row {index}: no unique source point identity")
            point_id, _ = ref(source_row["id"])
        if point_id in seen_ids:
            raise ValueError(f"Result row {index}: duplicate point ID {point_id}")
        seen_ids.add(point_id)

        labels = sorted({part.strip() for part in row["labels"].split(",") if part.strip()})
        unknown = set(labels) - allowed
        if unknown or any(not TAG.fullmatch(label) for label in labels):
            raise ValueError(f"Result row {index}: unknown or invalid labels {sorted(unknown)}")
        archetypes = sorted({part.strip() for part in row["archtype"].split(",") if part.strip()})
        for name in archetypes:
            archetype_marker(name)

        record = {
            "id": point_id,
            "haystackCur": source_row["haystackCur"].strip(),
            "equipRef": ref(source_row["equipRef"])[0] if source_row["equipRef"].strip() else "",
            "navName": source_row["navName"].strip(),
            "labels": ", ".join(labels),
            "archetypes": ", ".join(archetypes),
        }
        if not record["haystackCur"]:
            skipped.append({**record, "reason": "missing haystackCur in source export"})
        elif not labels:
            skipped.append({**record, "reason": "no predicted tags"})
        else:
            plan.append(record)
    if len(seen_ids) != len(src):
        raise ValueError(f"Results cover {len(seen_ids)} of {len(src)} source points")
    return plan, skipped, projects.pop()


def render_chunk(records: list[dict], project: str, number: int) -> str:
    lines = [
        f"// Project: {project}; chunk {number}; {len(records)} point records",
        "// Run in this project's Code app. The script verifies every point before committing.",
        "do",
    ]
    for index, row in enumerate(records):
        var = f"r{index}"
        lines.append(f"  {var}: readById({row['id']}, false)")
        lines.append(f'  if ({var} == null) throw {axon_string("Missing point " + row["id"])}')
        lines.append(f'  if (not {var}.has("point")) throw {axon_string("Not a point " + row["id"])}')
        lines.append(
            f'  if ({var}["haystackCur"] != {axon_string(row["haystackCur"])}) '
            f'throw {axon_string("Path changed for " + row["id"])}'
        )
        lines.append(
            f'  if ({var}["navName"] != {axon_string(row["navName"])}) '
            f'throw {axon_string("Name changed for " + row["id"])}'
        )
        if row["equipRef"]:
            lines.append(
                f'  if ({var}["equipRef"] != {row["equipRef"]}) '
                f'throw {axon_string("Equipment changed for " + row["id"])}'
            )
    lines.append("  // Preflight passed for this chunk. Add missing markers and archetype metadata.")
    for index, row in enumerate(records):
        rec = f"r{index}"
        changes = f"c{index}"
        lines.append(f"  {changes}: {{}}")
        for label in row["labels"].split(", "):
            lines.append(
                f'  if (not {rec}.has("{label}")) '
                f'{changes} = {changes}.set("{label}", marker())'
            )
        for name in filter(None, row["archetypes"].split(", ")):
            marker_name = archetype_marker(name)
            lines.append(
                f'  if (not {rec}.has("{marker_name}")) '
                f'{changes} = {changes}.set("{marker_name}", marker())'
            )
        lines.append(f'  if (not {rec}.has("mlTagged")) {changes} = {changes}.set("mlTagged", marker())')
        if row["archetypes"]:
            lines.append(
                f'  if ({rec}["mlArchetypes"] != {axon_string(row["archetypes"])}) '
                f'{changes} = {changes}.set("mlArchetypes", {axon_string(row["archetypes"])})'
            )
        lines.append(f"  if (not {changes}.isEmpty) commit(diff({rec}, {changes}))")
    lines.extend([f'  "Applied chunk {number}: {len(records)} points"', "end", ""])
    return "\n".join(lines)


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--schema", type=Path, default=SCHEMA)
    parser.add_argument("--out", type=Path, default=BASE / "exports" / "skyspark")
    parser.add_argument("--chunk-size", type=int, default=50)
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    plan, skipped, project = build_plan(args.source, args.results, args.schema)
    args.out.mkdir(parents=True, exist_ok=True)
    fields = ["id", "haystackCur", "equipRef", "navName", "labels", "archetypes"]
    write_csv(args.out / "plan.csv", plan, fields)
    write_csv(args.out / "skipped.csv", skipped, fields + ["reason"])
    with args.schema.open("r", encoding="utf-8-sig", newline="") as handle:
        label_order = next(csv.reader(handle))[1:]
    arch_columns = sorted(
        {archetype_marker(name) for row in plan for name in filter(None, row["archetypes"].split(", "))}
    )
    matrix = []
    for row in plan:
        present = set(row["labels"].split(", "))
        arches = {archetype_marker(name) for name in filter(None, row["archetypes"].split(", "))}
        matrix.append(
            {**{field: row[field] for field in ("id", "haystackCur", "equipRef", "navName")},
             **{tag: "M" if tag in present else "" for tag in label_order},
             **{tag: "M" if tag in arches else "" for tag in arch_columns}}
        )
    write_csv(
        args.out / "point_tag_matrix.csv",
        matrix,
        ["id", "haystackCur", "equipRef", "navName", *label_order, *arch_columns],
    )
    for offset in range(0, len(plan), args.chunk_size):
        number = offset // args.chunk_size + 1
        path = args.out / f"apply_{number:03d}.axon"
        path.write_text(render_chunk(plan[offset : offset + args.chunk_size], project, number), encoding="utf-8")
    print(f"Project: {project}; ready: {len(plan)}; skipped: {len(skipped)}")
    print("Skipped reasons:", dict(Counter(row["reason"] for row in skipped)))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
