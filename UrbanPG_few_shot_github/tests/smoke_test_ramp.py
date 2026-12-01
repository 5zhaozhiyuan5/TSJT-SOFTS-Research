"""CPU smoke tests for all three RAMP experiment arms."""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ramp_components import RAMPTemporalPrompt, build_train_mode_bank


def main():
    torch.manual_seed(2026)
    device = torch.device("cpu")
    bank_histories = torch.randn(24, 12, 7, device=device)
    # A stride of 12 makes histories non-overlapping; self-matches are still
    # excluded during training retrieval.
    bank_starts = torch.arange(24, device=device) * 12
    mode_bank = build_train_mode_bank(bank_histories, bank_starts)

    query = torch.randn(4, 12, 7, device=device)
    query_starts = bank_starts[:4]

    for experiment in ("A", "B", "C"):
        module = RAMPTemporalPrompt(
            input_len=12,
            d_model=32,
            hidden_dim=24,
            rank=4,
            mode=experiment,
            topk=4,
            retrieval_temperature=0.2,
            bank_exclusion_steps=12,
        ).to(device)
        module.set_mode_bank(mode_bank)
        calendar = torch.randn(4, 32, 7, 1, device=device)
        delta, diagnostics = module(
            query,
            query_starts=query_starts,
            calendar_prompt=calendar,
        )
        assert delta.shape == (4, 32, 7, 1), (experiment, delta.shape)
        assert torch.isfinite(delta).all(), experiment
        assert all(torch.isfinite(value).all() for value in diagnostics.values()), experiment

        loss = delta.square().mean() + 0.01 * delta.abs().mean()
        loss.backward()
        missing = [
            name for name, parameter in module.named_parameters()
            if parameter.requires_grad and parameter.grad is None
        ]
        assert not missing, (experiment, missing)
        assert all(
            torch.isfinite(parameter.grad).all()
            for parameter in module.parameters()
            if parameter.requires_grad and parameter.grad is not None
        ), experiment

        if experiment in ("B", "C"):
            assert diagnostics["ramp_retrieval_excluded_fraction"] > 0
            assert diagnostics["ramp_retrieval_valid_query_ratio"] == 1
        print(
            "[PASS] RAMP-{} shape={} params={} delta_norm={:.6e} "
            "gate={:.4f} retrieval_conf={:.4f}".format(
                experiment,
                tuple(delta.shape),
                sum(p.numel() for p in module.parameters()),
                diagnostics["ramp_delta_norm"].item(),
                diagnostics["ramp_gate_mean"].item(),
                diagnostics.get(
                    "ramp_retrieval_confidence",
                    torch.tensor(0.0),
                ).item(),
            )
        )

    print("[PASS] all RAMP arms: forward, finite values, overlap mask, backward")


if __name__ == "__main__":
    main()
