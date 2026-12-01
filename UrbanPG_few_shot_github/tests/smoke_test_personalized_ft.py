"""CPU smoke test for UrbanPG personalized fine-tuning modules.

Run from UrbanPG_few_shot_github:
    python tests/smoke_test_personalized_ft.py
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model_pre import UrbanPG as PretrainUrbanPG
from model_fine_adapt import UrbanPGPersonalizedFT
from personalized_ft import (
    make_weak_traffic_view,
    traffic_pattern_aware_consistency_loss,
)


def main():
    torch.manual_seed(7)
    device = torch.device("cpu")
    batch, history, nodes, horizon = 2, 12, 8, 12

    backbone = PretrainUrbanPG(
        device=device,
        input_dim=3,
        d_model=256,
        input_len=history,
        output_len=horizon,
    )
    for parameter in backbone.parameters():
        parameter.requires_grad = False

    model = UrbanPGPersonalizedFT(
        device=device,
        input_dim=3,
        d_model=256,
        num_nodes=nodes,
        input_len=history,
        output_len=horizon,
        model_p=backbone,
        use_freq_prompt=True,
    )
    for parameter in model.conv.parameters():
        parameter.requires_grad = False
    for parameter in model.st_module.parameters():
        parameter.requires_grad = False
    for parameter in model.regression_layer.parameters():
        parameter.requires_grad = False

    x = torch.randn(batch, history, nodes, 3)
    x[..., 1] = torch.rand(batch, history, nodes)
    x[..., 2] = torch.randint(0, 7, (batch, history, nodes)).float()

    prediction, auxiliary = model(x, training=True, return_aux=True)
    assert prediction.shape == (batch, horizon, nodes, 1), prediction.shape
    assert auxiliary["prompt_context"].shape == (batch, 256, nodes, 1)
    assert auxiliary["node_emb_used"].shape == (256, nodes)
    assert auxiliary["dynamic_prompt_context"].shape == (batch, 256, nodes, 1)
    assert auxiliary["normalized_traffic"].shape == (batch, 256, nodes, 1)
    assert auxiliary["temporal_prompt"].shape == (batch, 256, nodes, 1)
    assert auxiliary["node_prompt"].shape == (batch, 256, nodes, 1)

    # A dedicated generator must reproduce the exact same weak view.
    generator_a = torch.Generator(device=device).manual_seed(1234)
    generator_b = torch.Generator(device=device).manual_seed(1234)
    weak_view = make_weak_traffic_view(x, generator=generator_a)
    weak_view_repeat = make_weak_traffic_view(x, generator=generator_b)
    assert torch.equal(weak_view, weak_view_repeat)

    # The dynamic representation is the full prompt representation without
    # the static node-identity prompt.
    dynamic_context = model.get_prompt_context(
        x,
        node_emb_override=auxiliary["node_emb_used"],
        include_node_prompt=False,
    )
    assert torch.allclose(
        dynamic_context, auxiliary["dynamic_prompt_context"], atol=1e-6
    )
    weak_context = model.get_prompt_context(
        weak_view,
        node_emb_override=auxiliary["node_emb_used"],
    )
    dynamic_weak_context = model.get_prompt_context(
        weak_view,
        node_emb_override=auxiliary["node_emb_used"],
        include_node_prompt=False,
    )
    sampling_generator = torch.Generator(device=device).manual_seed(4321)
    consistency, diagnostics = traffic_pattern_aware_consistency_loss(
        auxiliary["dynamic_prompt_context"],
        dynamic_weak_context,
        x[..., 0],
        max_nodes=nodes,
        similarity_threshold=0.5,
        sampling_generator=sampling_generator,
    )
    assert torch.isfinite(consistency)
    total = prediction.square().mean() + 0.05 * consistency
    total.backward()

    assert model.freq_prompt is not None
    assert model.freq_prompt.freq_logits.grad is not None
    assert model.node_emb.grad is not None
    assert model.t_emb.time_day1.grad is not None
    assert torch.isfinite(model.freq_prompt.freq_logits.grad).all()
    assert torch.isfinite(model.node_emb.grad).all()

    model.set_rpr_seed(9876)
    rpr_first = model.apply_rpr(model.node_emb.detach().t(), training=True)
    model.set_rpr_seed(9876)
    rpr_second = model.apply_rpr(model.node_emb.detach().t(), training=True)
    assert torch.equal(rpr_first, rpr_second)

    print("[PASS] prediction_shape={}".format(tuple(prediction.shape)))
    print("[PASS] prompt_context_shape={}".format(tuple(auxiliary["prompt_context"].shape)))
    print("[PASS] dynamic_prompt_context_shape={}".format(
        tuple(auxiliary["dynamic_prompt_context"].shape)
    ))
    print("[PASS] independent_augmentation_generator=true")
    print("[PASS] dynamic_representation_excludes_node_prompt=true")
    print("[PASS] consistency_loss={:.6f}".format(consistency.item()))
    print("[PASS] positive_cosine={:.6f}".format(
        diagnostics["cons_positive_cosine"].item()
    ))
    print("[PASS] frequency_prompt_grad_norm={:.6e}".format(
        model.freq_prompt.freq_logits.grad.norm().item()
    ))
    print("[PASS] node_embedding_grad_norm={:.6e}".format(
        model.node_emb.grad.norm().item()
    ))


if __name__ == "__main__":
    main()
