"""Collect auditable E0-E4 outcomes, including absent arms and generator health.

Usage (from UrbanPG_few_shot_github):
python experiments/reaugment_promptgain_20261130/collect_results.py \
  --root experiments/reaugment_promptgain_20261130/outputs/CAD5_few_shot/seed6666
"""
import argparse
import csv
import json
from pathlib import Path
import statistics


def load_json(path):
    if path.is_file():
        return json.loads(path.read_text(encoding="utf8"))
    return {}


def aggregate_jsonl(path, fields):
    if not path.is_file():
        return {"records": 0}
    accum = {f: [] for f in fields}
    records = 0
    with path.open(encoding="utf8") as fp:
        for line in fp:
            if not line.strip():
                continue
            rec = json.loads(line)
            records += 1
            for name in fields:
                x = rec.get(name)
                if isinstance(x, (int, float)) and x == x:
                    accum[name].append(float(x))
    out = {"records": records}
    for name, values in accum.items():
        if values:
            out[name + "_mean"] = statistics.fmean(values)
            out[name + "_min"] = min(values)
            out[name + "_max"] = max(values)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    args = p.parse_args()
    base = Path(args.root)
    rows = []
    for arm in ("E0", "E1", "E2", "E3", "E4"):
        folder = base / arm
        fine = next(folder.glob("finetune/*/final_summary.json"), None) if folder.is_dir() else None
        summary = load_json(fine) if fine else {}
        reward = aggregate_jsonl(folder / "rewards.jsonl",
                                  ("zoo_mean", "zoo_std", "mixed_mean", "mixed_std", "gain"))
        vmae = aggregate_jsonl(folder / "vmae_updates.jsonl",
                               ("reconstruction_mse", "kl_loss", "total_loss", "grad_norm"))
        grpo = aggregate_jsonl(folder / "grpo_updates.jsonl",
                               ("policy_loss", "reward_std", "reward_group_std_mean",
                                "reward_group_std_lt_1e5", "advantage_std",
                                "log_prob_mean", "prior_grad_norm"))
        generation = load_json(folder / "generation_diagnostics.json")
        prior = load_json(folder / "grpo_summary.json")
        audit = load_json(folder / "audit.json")
        row = {"arm": arm, "status": "complete" if fine else "not_run_or_incomplete",
               **summary}
        for prefix, item in (("reward", reward), ("vmae", vmae), ("grpo", grpo),
                             ("generated", generation), ("prior", prior)):
            for key, val in item.items():
                row[prefix + "_" + key] = val
        row["audit_present"] = bool(audit)
        rows.append(row)
    base.mkdir(parents=True, exist_ok=True)
    (base / "experiment_summary.json").write_text(
        json.dumps({"results": rows}, ensure_ascii=False, indent=2), encoding="utf8")
    columns = sorted({key for row in rows for key in row})
    with (base / "experiment_summary.csv").open("w", encoding="utf8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["arm"], row["status"], "test_mae=", row.get("test_mae"))


if __name__ == "__main__":
    main()
