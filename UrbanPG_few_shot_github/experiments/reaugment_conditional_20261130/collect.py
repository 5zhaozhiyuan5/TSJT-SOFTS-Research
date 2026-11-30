"""Summarize actual MAE and data modifications across G1/G2 and E1 reference."""
import argparse
import csv
import json
from pathlib import Path


def read(p):
    return json.loads(p.read_text(encoding="utf8")) if p.is_file() else {}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",required=True)
    p.add_argument("--oldroot",required=True)
    p.add_argument("--city",default="CAD5_few_shot")
    a=p.parse_args()
    base=Path(a.root)
    orig=read(Path(a.oldroot)/"E1"/"finetune"/a.city/"final_summary.json")
    out=[]
    for arm in ("G1","G2"):
        logs=base/arm
        result=read(logs/"finetune"/a.city/"final_summary.json")
        diag=read(logs/"conditional_audit.json")
        out.append({"arm":arm,"status":"complete" if result else "not_run",
                    "old_E1_test_mae":orig.get("test_mae"),
                    "test_mae":result.get("test_mae"),
                    "mae_improvement_vs_E1":orig["test_mae"]-result["test_mae"] if orig and result else None,
                    "val_mae":result.get("best_validation_mae"),
                    "best_epoch":result.get("best_epoch"),
                    "synthetic_pool_count":diag.get("selected_generated"),
                    "mean_abs_correction":diag.get("mean_abs_correction_selected"),
                    "boundary_before":diag.get("future_history_border_jump_before"),
                    "boundary_after":diag.get("future_history_border_jump_after"),
                    "origin_hash":diag.get("source_sha256"),
                    "output_hash":diag.get("output_sha256")})
    (base/"experiment_summary.json").write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding="utf8")
    with (base/"experiment_summary.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    print(json.dumps(out,indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
