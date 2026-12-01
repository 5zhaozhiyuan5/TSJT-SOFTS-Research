"""UrbanPG target-city fine-tuning adapter.

This subclass leaves the pretrained convolution, STCA encoder and prediction
head untouched. It adds optional frequency-conditioned, reversible-
normalization, node-by-horizon output-calibration, and history-conditioned
residual adapters to target fine-tuning, and exposes a prompt-conditioned
feature for the auxiliary consistency objective.
"""
import torch

from model_fine import UrbanPG
from personalized_ft import (
    FrequencyAwareTemporalPrompt,
    HistoryConditionedResidualAdapter,
    LowRankRegressionAdapter,
    NodeHorizonOutputCalibration,
    PersonalizedRevIN,
)


class UrbanPGPersonalizedFT(UrbanPG):
    def __init__(
        self,
        device,
        input_dim=3,
        d_model=256,
        num_nodes=170,
        input_len=12,
        output_len=12,
        dropout=0.1,
        model_p=None,
        use_freq_prompt=False,
        freq_hidden_dim=64,
        freq_alpha_init=0.05,
        use_revin_adapter=False,
        use_output_calibration=False,
        use_history_adapter=False,
        history_adapter_hidden_dim=32,
        use_regression_lora=False,
        regression_lora_rank=4,
        regression_lora_alpha=4.0,
    ):
        super().__init__(
            device=device,
            input_dim=input_dim,
            d_model=d_model,
            num_nodes=num_nodes,
            input_len=input_len,
            output_len=output_len,
            dropout=dropout,
            model_p=model_p,
        )
        self.use_freq_prompt = bool(use_freq_prompt)
        self._rpr_generator = None
        self.revin_adapter = (
            PersonalizedRevIN(num_nodes=num_nodes)
            if use_revin_adapter
            else None
        )
        self.output_calibration = (
            NodeHorizonOutputCalibration(
                num_nodes=num_nodes,
                output_len=output_len,
            )
            if use_output_calibration
            else None
        )
        self.history_adapter = (
            HistoryConditionedResidualAdapter(
                num_nodes=num_nodes,
                input_len=input_len,
                output_len=output_len,
                hidden_dim=history_adapter_hidden_dim,
            )
            if use_history_adapter
            else None
        )
        self.freq_prompt = (
            FrequencyAwareTemporalPrompt(
                input_len=input_len,
                d_model=self.node_emb.shape[0],
                hidden_dim=freq_hidden_dim,
                alpha_init=freq_alpha_init,
            )
            if self.use_freq_prompt
            else None
        )
        # Preserve identical same-seed initialization for all shared modules.
        self.regression_lora = (
            LowRankRegressionAdapter(
                hidden_dim=self.node_emb.shape[0],
                output_len=output_len,
                rank=regression_lora_rank,
                alpha=regression_lora_alpha,
            )
            if use_regression_lora
            else None
        )

    def set_rpr_seed(self, seed):
        """Set a dedicated random stream for RPR node replacement."""
        self._rpr_generator = torch.Generator(device=self.node_emb.device)
        self._rpr_generator.manual_seed(int(seed))

    def apply_rpr(self, embeddings, training=True):
        """RPR with an optional isolated RNG stream.

        When no dedicated generator is configured, preserve the original
        UrbanPG implementation and global-RNG behavior.
        """
        if self._rpr_generator is None:
            return super().apply_rpr(embeddings, training=training)
        if not training or self.p == 0:
            return embeddings

        num_nodes, emb_dim = embeddings.shape
        device = embeddings.device
        replace_mask = torch.rand(
            num_nodes, 1, device=device, generator=self._rpr_generator
        ) < self.p
        strategy_mask = torch.rand(
            num_nodes, 1, device=device, generator=self._rpr_generator
        ) < self.alpha
        random_idx = torch.randint(
            0, num_nodes, (num_nodes,), device=device,
            generator=self._rpr_generator,
        )
        random_emb = embeddings[random_idx]
        shared_emb = self.shared_embed.expand(num_nodes, -1)
        replace_emb = torch.where(strategy_mask, shared_emb, random_emb)
        return torch.where(replace_mask, replace_emb, embeddings)

    def _prepare_input(self, x, revin_stats=None):
        if self.revin_adapter is None:
            return x, None, None
        return self.revin_adapter.normalize_input(x, stats=revin_stats)

    def _temporal_prompt(self, x):
        """Build the original calendar prompt and optional frequency residual."""
        time_features = x[..., 1:3]
        day_index = (time_features[:, -1, :, 0] * self.t_emb.time).long()
        week_index = time_features[:, -1, :, 1].long()

        day_index = day_index.clamp_(0, self.t_emb.time_day1.shape[0] - 1)
        week_index = week_index.clamp_(0, self.t_emb.time_week1.shape[0] - 1)

        day_embedding = self.t_emb.time_day1[day_index]
        week_embedding = self.t_emb.time_week1[week_index]
        temporal_prompt = (day_embedding + week_embedding).transpose(1, 2).unsqueeze(-1)

        diagnostics = None
        if self.freq_prompt is not None:
            calendar_norm = temporal_prompt.detach().float().square().mean().sqrt()
            delta, diagnostics = self.freq_prompt(x[..., 0])
            delta_norm = delta.detach().float().square().mean().sqrt()
            diagnostics["calendar_prompt_norm"] = calendar_norm
            diagnostics["freq_prompt_ratio"] = delta_norm / (calendar_norm + 1e-8)
            temporal_prompt = temporal_prompt + delta
        return temporal_prompt, diagnostics

    def _get_node_prompt(self, x, training=False, node_emb_override=None):
        if node_emb_override is None:
            node_embedding_base = self.apply_rpr(
                self.node_emb.permute(1, 0), training
            ).permute(1, 0)
        else:
            if node_emb_override.shape != self.node_emb.shape:
                raise ValueError(
                    "node_emb_override must have shape [D, N]={}, got {}".format(
                        tuple(self.node_emb.shape), tuple(node_emb_override.shape)
                    )
                )
            node_embedding_base = node_emb_override

        node_prompt = node_embedding_base.unsqueeze(0).unsqueeze(-1).expand(
            x.shape[0], -1, -1, 1
        )
        return node_embedding_base, node_prompt

    def get_prompt_context(
        self,
        x,
        node_emb_override=None,
        revin_stats=None,
        include_node_prompt=True,
    ):
        """Return the prompt-conditioned representation entering STCA.

        Full mode preserves the original representation. Dynamic mode removes
        the static node-identity prompt so cross-view consistency focuses on
        traffic-conditioned and temporal-prompt information.
        """
        model_input, _, _ = self._prepare_input(x, revin_stats=revin_stats)
        temporal_prompt, _ = self._temporal_prompt(model_input)
        projected_traffic = self.conv(model_input[..., 0:1])
        normalized_traffic = self.st_module.norm1(projected_traffic)
        dynamic_context = normalized_traffic * (1.0 + temporal_prompt)
        if not include_node_prompt:
            return dynamic_context

        node_embedding_base, node_prompt = self._get_node_prompt(
            model_input, training=False, node_emb_override=node_emb_override
        )
        return dynamic_context + node_prompt

    def forward(
        self,
        x,
        training=False,
        return_aux=False,
        node_emb_override=None,
    ):
        # x: [B, T, N, 3], traffic channel first, calendar features next.
        model_input, revin_stats, revin_diagnostics = self._prepare_input(x)
        node_embedding_base, node_prompt = self._get_node_prompt(
            model_input, training=training, node_emb_override=node_emb_override
        )
        temporal_prompt, freq_diagnostics = self._temporal_prompt(model_input)

        projected_traffic = self.conv(model_input[..., 0:1])
        hidden = self.st_module(
            projected_traffic,
            temporal_prompt,
            node_prompt,
            node_embedding_base,
        )
        prediction = self.regression_layer(hidden)
        regression_lora_diagnostics = None
        regression_lora_correction = None
        if self.regression_lora is not None:
            regression_lora_correction, regression_lora_diagnostics = (
                self.regression_lora(hidden)
            )
            prediction = prediction + regression_lora_correction
        if self.revin_adapter is not None:
            prediction = self.revin_adapter.denormalize(
                prediction, revin_stats
            )
        calibration_diagnostics = None
        if self.output_calibration is not None:
            prediction, calibration_diagnostics = self.output_calibration(
                prediction
            )
        history_adapter_diagnostics = None
        history_adapter_correction = None
        if self.history_adapter is not None:
            history_adapter_correction, history_adapter_diagnostics = (
                self.history_adapter(x[..., 0])
            )
            prediction = prediction + history_adapter_correction

        if not return_aux:
            return prediction

        normalized_traffic = self.st_module.norm1(projected_traffic)
        dynamic_prompt_context = normalized_traffic * (1.0 + temporal_prompt)
        prompt_context = dynamic_prompt_context + node_prompt
        def rms(value):
            return value.detach().float().square().mean().sqrt()

        prompt_component_diagnostics = {
            "prompt_traffic_rms": rms(normalized_traffic),
            "prompt_temporal_rms": rms(temporal_prompt),
            "prompt_node_rms": rms(node_prompt),
            "prompt_dynamic_rms": rms(dynamic_prompt_context),
            "prompt_full_rms": rms(prompt_context),
            "prompt_node_to_dynamic_ratio": (
                rms(node_prompt) / (rms(dynamic_prompt_context) + 1e-8)
            ),
            "prompt_temporal_to_traffic_ratio": (
                rms(temporal_prompt) / (rms(normalized_traffic) + 1e-8)
            ),
        }
        auxiliary = {
            "prompt_context": prompt_context,
            "dynamic_prompt_context": dynamic_prompt_context,
            "prompt_component_diagnostics": prompt_component_diagnostics,
            "normalized_traffic": normalized_traffic,
            "temporal_prompt": temporal_prompt,
            "node_prompt": node_prompt,
            "node_emb_used": node_embedding_base,
            "freq_diagnostics": freq_diagnostics,
            "revin_stats": revin_stats,
            "revin_diagnostics": revin_diagnostics,
            "output_calibration_diagnostics": calibration_diagnostics,
            "history_adapter_diagnostics": history_adapter_diagnostics,
            "history_adapter_correction": history_adapter_correction,
            "regression_lora_diagnostics": regression_lora_diagnostics,
            "regression_lora_correction": regression_lora_correction,
            "rpr_diagnostics": {
                "rpr_replace_probability": float(self.p),
                "rpr_shared_strategy_probability": float(self.alpha),
                "rpr_expected_shared_fraction": float(self.p * self.alpha),
                "rpr_expected_random_fraction": float(self.p * (1.0 - self.alpha)),
            },
        }
        return prediction, auxiliary
