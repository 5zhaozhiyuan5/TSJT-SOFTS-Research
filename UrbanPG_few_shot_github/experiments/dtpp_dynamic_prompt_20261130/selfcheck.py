"""CPU smoke tests for DTPP integration into the frozen UrbanPG backbone."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn as nn

from model_pre import ST_Encoder
from model_fine import UrbanPG


class TinyFrozenUrbanPGBackbone(nn.Module):
    def __init__(self, horizon=12):
        super().__init__()
        self.conv = nn.Conv2d(12, 256, kernel_size=1)
        self.st_module = ST_Encoder(256)
        self.regression_layer = nn.Conv2d(256, horizon, kernel_size=1)
        for parameter in self.parameters():
            parameter.requires_grad = False


def build_model(nodes=7):
    backbone = TinyFrozenUrbanPGBackbone()
    return UrbanPG(
        device=torch.device("cpu"),
        input_dim=3,
        d_model=256,
        num_nodes=nodes,
        input_len=12,
        output_len=12,
        dropout=0.1,
        model_p=backbone,
    )


def main():
    torch.manual_seed(2026)
    batch, steps, nodes = 3, 12, 7
    x = torch.zeros(batch, steps, nodes, 3)
    x[..., 0] = torch.randn(batch, steps, nodes)
    x[..., 1] = 0.25
    x[..., 2] = 2.0
    x[1, :, :, 0] += torch.linspace(-1, 1, steps).view(steps, 1)
    x[2, :, :, 0] += torch.sin(torch.linspace(0, 3.14, steps)).view(steps, 1)

    # Original static-prompt path remains executable and keeps its output shape.
    baseline = build_model(nodes)
    baseline.eval()
    with torch.no_grad():
        baseline_output = baseline(x)
    assert baseline_output.shape == (batch, 12, nodes, 1)
    assert torch.isfinite(baseline_output).all()

    # DTPP path sends [B,D,N] dynamic node embeddings into frozen DLGA.
    model = build_model(nodes)
    model.enable_dynamic_prompt(memory_size=8, memory_heads=4, state_dim=32, dropout=0.0,
                               init_prompt_scale=0.25)
    model.train()
    output = model(x, training=True)
    assert output.shape == (batch, 12, nodes, 1)
    assert torch.isfinite(output).all()
    assert len(model.last_dtpp_stats["memory_top1_usage"]) == 8
    assert abs(sum(model.last_dtpp_stats["memory_top1_usage"]) - 1.0) < 1e-5
    assert 0.0 <= model.last_dtpp_stats["attention_entropy_normalized"] <= 1.0 + 1e-5

    loss = output.square().mean()
    loss.backward()
    required = [
        model.dynamic_prompt.local_encoder[0].weight,
        model.dynamic_prompt.dilated_encoder[0].weight,
        model.dynamic_prompt.temporal_fusion[0].weight,
        model.dynamic_prompt.query_projection[0].weight,
        model.dynamic_prompt.memory_keys,
        model.dynamic_prompt.memory_values,
        model.dynamic_prompt.gate[0].weight,
        model.dynamic_prompt.prompt_projection[0].weight,
        model.dynamic_prompt.prompt_scale,
    ]
    for parameter in required:
        assert parameter.grad is not None, "Missing gradient for " + str(tuple(parameter.shape))
        assert torch.isfinite(parameter.grad).all()
        assert float(parameter.grad.abs().sum()) > 0.0

    backbone_trainable = [
        parameter for name, parameter in model.named_parameters()
        if name.startswith(("conv.", "st_module.", "regression_layer.")) and parameter.requires_grad
    ]
    assert not backbone_trainable, "Frozen pretrained backbone unexpectedly became trainable"
    dynamic_count = sum(p.numel() for p in model.dynamic_prompt.parameters())
    assert dynamic_count > 100_000, "DTPP did not attach the intended non-trivial module"
    print("[DTPP SELF-CHECK PASS]")
    print({
        "baseline_output_shape": list(baseline_output.shape),
        "dtpp_output_shape": list(output.shape),
        "dynamic_prompt_parameters": dynamic_count,
        "total_trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "attention_entropy_normalized": model.last_dtpp_stats["attention_entropy_normalized"],
        "memory_top1_usage": model.last_dtpp_stats["memory_top1_usage"],
        "dynamic_to_static_norm_ratio": model.last_dtpp_stats["dynamic_to_static_norm_ratio"],
        "frozen_backbone_trainable_parameters": len(backbone_trainable),
    })


if __name__ == "__main__":
    main()
