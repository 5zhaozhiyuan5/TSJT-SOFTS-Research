"""Summarize DTPP controlled runs; no test-driven checkpoint selection."""
import argparse
import json
from pathlib import Path


def read_summary(root, arm, dataset):
    path = root / arm / "seed"  # actual path includes seed suffix, handled by caller
    return None


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--dataset",default="CAD5_few_shot")
    parser.add_argument("--seeds",default="6666 2026")
    args=parser.parse_args()
    rows=[]
    for seed in [int(x) for x in args.seeds.split()]:
        for arm in ("baseline","dtpp"):
            p=args.root/arm/f"seed{seed}"/args.dataset/"final_summary.json"
            if not p.is_file():
                rows.append({"seed":seed,"arm":arm,"status":"not_run"})
                continue
            d=json.loads(p.read_text(encoding="utf8"))
            rows.append({"seed":seed,"arm":arm,"status":"complete",
                         "best_epoch":d.get("best_epoch"),
                         "best_validation_mae":d.get("best_validation_mae"),
                         "test_mae":d.get("test_mae"),
                         "test_rmse":d.get("test_rmse"),
                         "test_mape":d.get("test_mape"),
                         "test_wmape":d.get("test_wmape"),
                         "total_optimizer_steps":d.get("total_optimizer_steps"),
                         "avg_epoch_train_s":d.get("avg_epoch_train_s"),
                         "cuda_peak_allocated_bytes":d.get("cuda_peak_allocated_bytes")})
    by_seed={}
    for row in rows:
        by_seed.setdefault(row["seed"],{})[row["arm"]]=row
    comparisons=[]
    for seed,arms in by_seed.items():
        if all(arms.get(a,{}).get("status")=="complete" for a in ("baseline","dtpp")):
            b,d=arms["baseline"],arms["dtpp"]
            comparisons.append({"seed":seed,
                "baseline_test_mae":b["test_mae"],"dtpp_test_mae":d["test_mae"],
                "delta_test_mae_dtpp_minus_baseline":d["test_mae"]-b["test_mae"],
                "baseline_validation_mae":b["best_validation_mae"],
                "dtpp_validation_mae":d["best_validation_mae"],
                "delta_validation_mae_dtpp_minus_baseline":d["best_validation_mae"]-b["best_validation_mae"],
                "delta_test_rmse":d["test_rmse"]-b["test_rmse"],
                "delta_test_mape":d["test_mape"]-b["test_mape"]})
    output={"dataset":args.dataset,"runs":rows,"paired_comparisons":comparisons,
            "interpretation":"Negative deltas favor DTPP. Test metrics are reported only after validation checkpoint selection."}
    args.root.mkdir(parents=True,exist_ok=True)
    (args.root/"comparison.json").write_text(json.dumps(output,indent=2,ensure_ascii=False),encoding="utf8")
    print(json.dumps(output,indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
