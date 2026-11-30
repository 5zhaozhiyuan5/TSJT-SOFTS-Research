"""Collect model-zoo and downstream validation/test metrics without inventing results."""
import argparse
import csv
import json
from pathlib import Path

def read(path):
    return json.loads(path.read_text(encoding="utf8")) if path.is_file() else {}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",required=True)
    p.add_argument("--city",default="CAD5_few_shot")
    args=p.parse_args()
    root=Path(args.root)
    rows=[]
    for arm in ("H1","H2"):
        folder=root/arm
        result=read(folder/"finetune"/args.city/"final_summary.json")
        zoo=read(folder/"prompt_zoo.json")
        anchor=read(folder/"anchor_diagnostics.json")
        cal=read(folder/"reward_calibration.json")
        gen=read(folder/"generation_diagnostics.json")
        rows.append({
            "arm":arm,"status":"complete" if result else "not_run",
            "test_mae":result.get("test_mae"),"test_rmse":result.get("test_rmse"),
            "val_mae":result.get("best_validation_mae"),"best_epoch":result.get("best_epoch"),
            "optimizer_steps":result.get("total_optimizer_steps"),
            "zoo_size":zoo.get("k"),
            "zoo_heldout_mse_mean":sum(m["heldout_mse"] for m in zoo.get("models",[]))/len(zoo["models"])
                if zoo.get("models") else None,
            "anchor_count":anchor.get("count"),
            "difficulty_center":cal.get("difficulty_center"),
            "fidelity_scale":cal.get("fidelity_scale"),
            "synthetic_count":gen.get("sample_count"),
            "boundary_jump_mean":gen.get("boundary_jump_mean"),
            "generator_seconds":read(folder/"grpo_summary.json").get("elapsed_s")
        })
    root.mkdir(parents=True,exist_ok=True)
    (root/"experiment_summary.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf8")
    with (root/"experiment_summary.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows,ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
