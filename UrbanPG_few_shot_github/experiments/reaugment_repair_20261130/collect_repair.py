"""Summarize F1/F2 and historical E1/E2 without altering checkpoints."""
import argparse
import csv
import json
from pathlib import Path


def read(p):
    return json.loads(p.read_text(encoding="utf8")) if p.is_file() else {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--oldroot", required=True)
    a = parser.parse_args()
    rows = []
    for arm, old in (("F1", "E1"), ("F2", "E2")):
        folder = Path(a.root) / arm
        historical = Path(a.oldroot) / old / "finetune" / "CAD5_few_shot" / "final_summary.json"
        output = folder / "finetune" / "CAD5_few_shot" / "final_summary.json"
        repair = read(folder / "repair_audit.json")
        prev = read(historical)
        new = read(output)
        rows.append({
            "arm": arm, "reference_arm": old,
            "reference_available": bool(prev), "new_complete": bool(new),
            "reference_mae": prev.get("test_mae"), "new_mae": new.get("test_mae"),
            "mae_change": new["test_mae"] - prev["test_mae"] if prev and new else None,
            "new_val_mae": new.get("best_validation_mae"),
            "reference_val_mae": prev.get("best_validation_mae"),
            "history_clipped_fraction": repair.get("history_clipped_fraction"),
            "future_clipped_fraction": repair.get("future_clipped_fraction"),
            "real_weekday_model_index_unique": str(repair.get("real_weekday_model_index_unique")),
            "synthetic_weekday_model_index_unique": str(repair.get("synthetic_weekday_model_index_unique")),
            "source_sha256": repair.get("source_sha256"),
            "output_sha256": repair.get("output_sha256")
        })
    out=Path(a.root)
    (out / "repair_summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
    with (out / "repair_summary.csv").open("w", encoding="utf8", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
