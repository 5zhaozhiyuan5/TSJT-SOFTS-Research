"""Post-train comparison for weekclock bug-fix controlled experiment.
Test is evaluated once per arm, never used for selecting checkpoints.
"""
import argparse
import csv
import json
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--city",default="CAD5_few_shot")
    a=p.parse_args()
    rows=[]
    for arm in ("C0","C1","J1"):
        path=a.root/arm/"finetune"/a.city/"final_summary.json"
        if path.is_file():
            data=json.loads(path.read_text(encoding="utf8"))
        else:data={}
        rows.append({"arm":arm,
                     "interpretation":{"C0":"corrected week embedding real-only",
                                       "C1":"corrected embedding original H2 weekday-zero",
                                       "J1":"corrected embedding repaired H2 anchor weekdays"}[arm],
                     "status":"complete" if data else "not_run",
                     "best_epoch":data.get("best_epoch"),
                     "validation_mae":data.get("best_validation_mae"),
                     "test_mae":data.get("test_mae"),
                     "test_rmse":data.get("test_rmse"),
                     "test_mape":data.get("test_mape"),
                     "test_wmape":data.get("test_wmape"),
                     "steps":data.get("total_optimizer_steps"),
                     "average_epoch_train_seconds":data.get("avg_epoch_train_s"),
                     "cuda_peak_allocated_bytes":data.get("cuda_peak_allocated_bytes")})
    for r in rows:
        if r["test_mae"] is not None:
            r["delta_from_old_h2_mae"]=r["test_mae"]-12.915614128112793
            r["delta_from_old_urbanpg_e0_mae"]=r["test_mae"]-12.815503
    a.root.mkdir(parents=True,exist_ok=True)
    (a.root/"experiment_summary.json").write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding="utf8")
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with (a.root/"experiment_summary.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("[summary]",json.dumps(rows,indent=2,ensure_ascii=False))
    if all(x["status"]=="complete" for x in rows):
        c0,c1,j1=rows
        # Only these within-branch comparisons isolate the clockfix vs synthetic.
        diag={"j1_vs_c1_test_mae":j1["test_mae"]-c1["test_mae"],
              "j1_vs_c1_validation_mae":j1["validation_mae"]-c1["validation_mae"],
              "j1_vs_c0_test_mae":j1["test_mae"]-c0["test_mae"],
              "j1_vs_c0_validation_mae":j1["validation_mae"]-c0["validation_mae"],
              "interpretation":"J1-C1 isolates synthetic weekday restoration under corrected decoder; J1-C0 is net augmentation effect under corrected decoder. Compare old H2 only as historical context."}
        (a.root/"controlled_comparison.json").write_text(json.dumps(diag,indent=2),encoding="utf8")
        print("[controlled]",json.dumps(diag,ensure_ascii=False))

if __name__=="__main__":
    main()
