"""Summarize independent FAF/OATS/SEMPO experiment results."""
import argparse
import csv
import json
from pathlib import Path


def read(p):
    return json.loads(p.read_text(encoding="utf8")) if p.exists() else {}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",required=True)
    p.add_argument("--city",default="CAD5_few_shot")
    args=p.parse_args()
    root=Path(args.root)
    rows=[]
    for arm in ("FAF","OATS","SEMPO"):
        folder=root/arm/"finetune"/args.city
        res=read(folder/"final_summary.json")
        rows.append({"arm":arm,"status":"complete" if res else "not_run",
                     "test_mae":res.get("test_mae"),"test_rmse":res.get("test_rmse"),
                     "validation_mae":res.get("best_validation_mae"),
                     "best_epoch":res.get("best_epoch"),
                     "steps":res.get("total_optimizer_steps"),
                     "epoch_train_s":res.get("avg_epoch_train_s"),
                     "peak_memory_bytes":res.get("cuda_peak_allocated_bytes"),
                     "fusion_log_exists":(folder/"fusion_updates.jsonl").exists()})
    root.mkdir(parents=True,exist_ok=True)
    (root/"experiment_summary.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf8")
    with (root/"experiment_summary.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
