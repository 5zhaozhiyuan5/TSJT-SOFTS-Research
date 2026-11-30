"""Summarize REAL-ONLY UrbanPG + three independent method adaptations."""
import argparse
import csv
import json
from pathlib import Path

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",required=True)
    ap.add_argument("--city",default="CAD5_few_shot")
    a=ap.parse_args()
    root=Path(a.root)
    rows=[]
    for arm in ("FAF","OATS","SEMPO"):
        path=root/arm/"finetune"/a.city/"final_summary.json"
        r=json.loads(path.read_text(encoding="utf8")) if path.is_file() else {}
        rows.append({"arm":arm,"status":"complete" if r else "not_run",
                     "test_mae":r.get("test_mae"),"test_rmse":r.get("test_rmse"),
                     "best_val_mae":r.get("best_validation_mae"),
                     "best_epoch":r.get("best_epoch"),
                     "optimizer_steps":r.get("total_optimizer_steps"),
                     "avg_epoch_train_s":r.get("avg_epoch_train_s"),
                     "cuda_peak_allocated_bytes":r.get("cuda_peak_allocated_bytes")})
    root.mkdir(parents=True,exist_ok=True)
    (root/"experiment_summary.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf8")
    with (root/"experiment_summary.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows,ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
