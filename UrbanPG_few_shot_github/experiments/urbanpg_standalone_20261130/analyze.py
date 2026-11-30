"""Post-run diagnostics, never used for selecting training updates.

Reads logs only AFTER training; test data is reported, never used for
checkpoint selection. Emits traceable evidence and explicit warnings.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics


def rows(p):
    if not p.exists():return []
    with p.open(encoding="utf8") as f:
        return [json.loads(s) for s in f if s.strip()]


def mean(v):
    v=[float(x) for x in v if x is not None and math.isfinite(float(x))]
    return statistics.mean(v) if v else None


def load(path):
    return json.loads(path.read_text(encoding="utf8")) if path.is_file() else None


def analyze(root,city,arm):
    folder=root/arm/"finetune"/city
    epoch=rows(folder/"epoch_metrics.jsonl")
    step=rows(folder/"step_metrics.jsonl")
    mechanism=rows(folder/"epoch_mechanism.jsonl")
    method=rows(folder/"standalone_updates.jsonl")
    horizons=rows(folder/"validation_horizons.jsonl")
    test=load(folder/"final_summary.json")
    auditor=load(folder/"data_audit.json")
    checkpoints=rows(folder/"checkpoint_events.jsonl")
    warnings=[]
    if not epoch:warnings.append("NO_EPOCH_METRICS")
    if not step:warnings.append("NO_STEP_METRICS")
    if not mechanism:warnings.append("NO_MECHANISM_METRICS")
    if not test:warnings.append("NO_FINAL_TEST")
    if any(e.get("observed_synthetic_windows",0)>0 for e in epoch):
        warnings.append("ERROR_OFFLINE_SYNTHETIC_PRESENT")
    if any(not m.get("no_offline_synthetic",False) for m in mechanism):
        warnings.append("ERROR_SYNTHETIC_IN_MECHANISM")
    if epoch and any(e.get("cuda_peak_allocated_bytes",0)<0 for e in epoch):
        warnings.append("INVALID_GPU_MEMORY")
    if arm=="FAF":
        active=sum(bool(m.get("faf_active")) for m in mechanism)
        if active==0:warnings.append("ERROR_FAF_NOT_ACTIVE")
        if method and mean(m.get("weight_std") for m in method)==0:
            warnings.append("FAF_WEIGHTS_ALL_EQUAL")
    elif arm=="OATS":
        active=sum(bool(m.get("oats_active")) for m in mechanism)
        if active==0:warnings.append("ERROR_OATS_NOT_ACTIVE")
        if method and mean(m.get("input_flow_change",0) for m in method)==0:
            warnings.append("OATS_NO_CHANGE")
    else:
        active=sum(bool(m.get("sempo_expert_active")) for m in mechanism)
        if active==0:warnings.append("ERROR_SEMPO_NO_EXPERT_GRAD")
        ent=mean(m.get("routing_effective_expert_count_mean") for m in method)
        if ent is not None and ent<1.2:warnings.append("SEMPO_ROUTER_COLLAPSE")
    gap=None
    if test and epoch:
        gap=float(test["test_mae"])-float(test["best_validation_mae"])
    out={"arm":arm,"city":city,"status":"complete" if test else "partial",
         "epochs_logged":len(epoch),"steps_logged":len(step),
         "method_epochs_logged":len(method),"mechanism_epochs_logged":len(mechanism),
         "checkpoints_logged":len(checkpoints),
         "best_validation_mae":test.get("best_validation_mae") if test else None,
         "test_mae":test.get("test_mae") if test else None,
         "test_rmse":test.get("test_rmse") if test else None,
         "best_epoch":test.get("best_epoch") if test else None,
         "test_minus_validation_mae":gap,
         "training_total_seconds":sum(float(e.get("train_seconds",0)) for e in epoch),
         "validation_total_seconds":sum(float(e.get("validation_seconds",0)) for e in epoch),
         "gpu_peak_allocated_bytes":max((int(e.get("cuda_peak_allocated_bytes",0)) for e in epoch),default=0),
         "grad_norm_mean":mean(e.get("prompt_grad_norm_mean") for e in epoch),
         "grad_clip_fraction_mean":mean(e.get("grad_clip_fraction") for e in epoch),
         "prompt_delta_l2_mean":mean(e.get("prompt_delta_l2") for e in epoch),
         "module_active_epochs":active,
         "train_probe_count":auditor.get("probed_windows") if auditor else None,
         "val_horizon_first":horizons[0].get("mae_each_horizon") if horizons else None,
         "val_horizon_last":horizons[-1].get("mae_each_horizon") if horizons else None,
         "warnings":warnings}
    if method:
        if arm=="FAF":
            out.update({"weight_std_mean":mean(r.get("weight_std") for r in method),
                        "effective_sample_size_mean":mean(r.get("weight_effective_sample_size") for r in method),
                        "rho_positive_fraction_mean":mean(r.get("rho_positive_fraction") for r in method)})
        if arm=="OATS":
            out.update({"aug_history_change_mean":mean(r.get("input_flow_change") for r in method),
                        "aug_future_change_mean":mean(r.get("future_flow_change") for r in method),
                        "aug_history_future_jump_delta_mean":mean(r.get("history_future_jump_delta") for r in method)})
        if arm=="SEMPO":
            out.update({"router_effective_experts_last":method[-1].get("routing_effective_expert_count_mean"),
                        "router_top1_counts_last":method[-1].get("routing_top1_expert_counts"),
                        "prompt_residual_l2_last":method[-1].get("prompt_residual_l2")})
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",required=True)
    ap.add_argument("--city",default="CAD5_few_shot")
    a=ap.parse_args()
    root=Path(a.root)
    output=[analyze(root,a.city,arm) for arm in ("FAF","OATS","SEMPO")]
    (root/"analysis.json").write_text(json.dumps(output,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")
    keys=sorted({k for row in output for k in row if not isinstance(row[k],(dict,list))})
    with (root/"analysis.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=keys,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(output)
    for row in output:
        print("[ANALYSIS]",row["arm"],"test_mae=",row.get("test_mae"),
              "mechanism_epochs=",row.get("module_active_epochs"),
              "warnings=",row.get("warnings"))
    if any(x.startswith("ERROR_") for r in output if r["status"]=="complete" for x in r["warnings"]):
        raise SystemExit("Critical diagnostic check failed; inspect analysis.json")


if __name__=="__main__":
    main()
