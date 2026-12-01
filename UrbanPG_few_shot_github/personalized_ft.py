"""Target-city personalized fine-tuning components for UrbanPG.

The modules in this file are used only during target-city fine-tuning.
They do not alter the pretrained general backbone or the STCA architecture.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrequencyAwareTemporalPrompt(nn.Module):
    """A small frequency-conditioned residual for UrbanPG's temporal prompt.

    Input traffic has shape [B, T, N]. The output is aligned with UrbanPG's
    temporal prompt shape [B, D, N, 1].
    """

    def __init__(self, input_len, d_model=256, hidden_dim=64, alpha_init=0.05):
        super().__init__()
        if input_len < 4:
            raise ValueError("FrequencyAwareTemporalPrompt requires input_len >= 4.")
        if not 0.0 <= alpha_init < 0.1:
            raise ValueError("alpha_init must be in [0, 0.1).")

        self.input_len = int(input_len)
        self.freq_bins = self.input_len // 2 + 1
        self.d_model = int(d_model)

        # Soft frequency selection. A positive initialization starts close to
        # passing most frequency bins instead of hard-dropping information.
        self.freq_logits = nn.Parameter(torch.full((self.freq_bins,), 1.5))

        feature_dim = 2 * self.freq_bins + 2
        self.delta_mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, self.d_model),
        )
        nn.init.normal_(self.delta_mlp[-1].weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.delta_mlp[-1].bias)

        self.gate_mlp = nn.Sequential(
            nn.Linear(2, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        nn.init.normal_(self.gate_mlp[-1].weight, mean=0.0, std=1e-2)
        nn.init.constant_(self.gate_mlp[-1].bias, -1.5)

        # Bound the residual scale to (0, 0.1), keeping the original temporal
        # prompt dominant at the beginning of fine-tuning.
        ratio = max(min(alpha_init / 0.1, 0.999), 1e-4)
        alpha_raw_init = math.atanh(ratio)
        self.alpha_raw = nn.Parameter(torch.tensor(alpha_raw_init, dtype=torch.float32))

    def forward(self, traffic):
        if traffic.ndim != 3:
            raise ValueError(
                "traffic must have shape [B, T, N], got {}".format(tuple(traffic.shape))
            )
        if traffic.shape[1] != self.input_len:
            raise ValueError(
                "Expected {} history steps, got {}".format(self.input_len, traffic.shape[1])
            )

        # Remove the local mean so the branch focuses on temporal variation,
        # not simply the absolute traffic level.
        centered = traffic - traffic.mean(dim=1, keepdim=True)
        spectrum = torch.fft.rfft(centered, dim=1, norm="ortho")  # [B, F, N]

        soft_mask = torch.sigmoid(self.freq_logits).view(1, self.freq_bins, 1)
        filtered_spectrum = spectrum * soft_mask

        # Keep real and imaginary components: amplitude-only features would
        # discard phase information about when a change occurs.
        spectral_features = torch.cat(
            [filtered_spectrum.real, filtered_spectrum.imag], dim=1
        ).permute(0, 2, 1)  # [B, N, 2F]

        power = spectrum.abs().square()
        probability = power / (power.sum(dim=1, keepdim=True) + 1e-8)
        entropy = -(
            probability * torch.log(probability.clamp_min(1e-8))
        ).sum(dim=1, keepdim=True)
        entropy = entropy / math.log(max(self.freq_bins, 2))  # [B, 1, N]

        energy = torch.sqrt(centered.square().mean(dim=1, keepdim=True) + 1e-8)
        log_energy = torch.log1p(energy)  # [B, 1, N]
        statistics = torch.cat([entropy, log_energy], dim=1).permute(0, 2, 1)
        # [B, N, 2]

        features = torch.cat([spectral_features, statistics], dim=-1)
        delta = self.delta_mlp(features)  # [B, N, D]
        gate = torch.sigmoid(self.gate_mlp(statistics))  # [B, N, 1]
        alpha = 0.1 * torch.tanh(self.alpha_raw)

        delta = (alpha * gate * delta).permute(0, 2, 1).unsqueeze(-1)
        diagnostics = {
            "freq_entropy": entropy.mean().detach(),
            "freq_energy": energy.mean().detach(),
            "freq_gate": gate.mean().detach(),
            "freq_delta_norm": delta.detach().square().mean().sqrt(),
            "freq_alpha": alpha.detach(),
            "freq_mask_mean": soft_mask.mean().detach(),
        }
        return delta, diagnostics


class PersonalizedRevIN(nn.Module):
    """Per-node reversible instance normalization with target affine terms.

    The statistics are computed from each input window, independently for
    each target node. The same statistics and affine parameters are reversed
    on the forecast so outputs remain in the original globally standardized
    traffic space expected by the dataset scaler.
    """

    def __init__(self, num_nodes, eps=1e-5):
        super().__init__()
        if int(num_nodes) <= 0:
            raise ValueError("num_nodes must be positive.")
        self.num_nodes = int(num_nodes)
        self.eps = float(eps)
        self.diagnostic_std_threshold = 0.05
        self.log_scale = nn.Parameter(torch.zeros(self.num_nodes))
        self.bias = nn.Parameter(torch.zeros(self.num_nodes))

    def _affine(self):
        scale = self.log_scale.exp().view(1, 1, self.num_nodes)
        bias = self.bias.view(1, 1, self.num_nodes)
        return scale, bias

    def normalize(self, traffic, stats=None):
        if traffic.ndim != 3 or traffic.shape[-1] != self.num_nodes:
            raise ValueError(
                "traffic must have shape [B,T,{}], got {}".format(
                    self.num_nodes, tuple(traffic.shape)
                )
            )
        if stats is None:
            mean = traffic.mean(dim=1, keepdim=True).detach()
            stdev = torch.sqrt(
                traffic.var(dim=1, unbiased=False, keepdim=True) + self.eps
            ).detach()
            stats = (mean, stdev)
        else:
            mean, stdev = stats

        scale, bias = self._affine()
        normalized = (traffic - mean) / stdev
        normalized = normalized * scale + bias
        diagnostics = {
            "revin_scale_mean": scale.detach().mean(),
            "revin_scale_min": scale.detach().min(),
            "revin_scale_max": scale.detach().max(),
            "revin_bias_abs_mean": bias.detach().abs().mean(),
            "revin_input_std_mean": stdev.detach().mean(),
            "revin_low_std_ratio": (
                stdev.detach() < self.diagnostic_std_threshold
            ).float().mean(),
        }
        return normalized, stats, diagnostics

    def normalize_input(self, x, stats=None):
        if x.ndim != 4 or x.shape[2] != self.num_nodes:
            raise ValueError(
                "x must have shape [B,T,{},C], got {}".format(
                    self.num_nodes, tuple(x.shape)
                )
            )
        normalized, stats, diagnostics = self.normalize(x[..., 0], stats=stats)
        x_normalized = x.clone()
        x_normalized[..., 0] = normalized
        return x_normalized, stats, diagnostics

    def denormalize(self, prediction, stats):
        if prediction.ndim != 4 or prediction.shape[2] != self.num_nodes:
            raise ValueError(
                "prediction must have shape [B,H,{},1], got {}".format(
                    self.num_nodes, tuple(prediction.shape)
                )
            )
        mean, stdev = stats
        scale, bias = self._affine()
        restored = (prediction[..., 0] - bias) / scale.clamp_min(self.eps)
        restored = restored * stdev + mean
        return restored.unsqueeze(-1)


class NodeHorizonOutputCalibration(nn.Module):
    """Small identity-initialized output calibration for target fine-tuning.

    A separate bounded affine correction is learned for every node and
    forecast horizon. It acts after the frozen UrbanPG regression head, so the
    pretrained backbone continues to receive the input distribution it saw
    during pretraining.
    """

    def __init__(self, num_nodes, output_len, max_log_scale=0.25, max_bias=0.25):
        super().__init__()
        if int(num_nodes) <= 0 or int(output_len) <= 0:
            raise ValueError("num_nodes and output_len must be positive.")
        if max_log_scale <= 0 or max_bias <= 0:
            raise ValueError("Calibration bounds must be positive.")

        self.num_nodes = int(num_nodes)
        self.output_len = int(output_len)
        self.max_log_scale = float(max_log_scale)
        self.max_bias = float(max_bias)
        shape = (1, self.output_len, self.num_nodes, 1)
        self.raw_log_scale = nn.Parameter(torch.zeros(shape))
        self.raw_bias = nn.Parameter(torch.zeros(shape))

    def effective_parameters(self):
        log_scale = self.max_log_scale * torch.tanh(self.raw_log_scale)
        bias = self.max_bias * torch.tanh(self.raw_bias)
        return log_scale, bias

    def forward(self, prediction):
        if (
            prediction.ndim != 4
            or prediction.shape[1] != self.output_len
            or prediction.shape[2] != self.num_nodes
            or prediction.shape[3] != 1
        ):
            raise ValueError(
                "prediction must have shape [B,{}, {},1], got {}".format(
                    self.output_len,
                    self.num_nodes,
                    tuple(prediction.shape),
                )
            )
        log_scale, bias = self.effective_parameters()
        calibrated = prediction * torch.exp(log_scale) + bias
        diagnostics = {
            "calibration_scale_mean": torch.exp(log_scale).detach().mean(),
            "calibration_scale_min": torch.exp(log_scale).detach().min(),
            "calibration_scale_max": torch.exp(log_scale).detach().max(),
            "calibration_bias_abs_mean": bias.detach().abs().mean(),
            "calibration_delta_abs_mean": (
                calibrated.detach() - prediction.detach()
            ).abs().mean(),
        }
        return calibrated, diagnostics

    def regularization_terms(self):
        """Return shrinkage and horizon-smoothness penalties."""
        log_scale, bias = self.effective_parameters()
        l2 = log_scale.square().mean() + bias.square().mean()
        if self.output_len > 1:
            smoothness = (
                log_scale[:, 1:] - log_scale[:, :-1]
            ).square().mean() + (
                bias[:, 1:] - bias[:, :-1]
            ).square().mean()
        else:
            smoothness = l2.new_zeros(())
        return l2, smoothness


class LowRankRegressionAdapter(nn.Module):
    """Zero-initialized low-rank residual on the frozen regression projection.

    Unlike a node/horizon affine calibration, this residual depends on the
    frozen STCA hidden representation and can specialize how target features
    map to each forecast horizon while leaving the pretrained head untouched.
    """

    def __init__(self, hidden_dim, output_len, rank=4, alpha=4.0):
        super().__init__()
        if int(hidden_dim) <= 0 or int(output_len) <= 0 or int(rank) <= 0:
            raise ValueError("hidden_dim, output_len, and rank must be positive.")
        if float(alpha) <= 0:
            raise ValueError("alpha must be positive.")
        self.hidden_dim = int(hidden_dim)
        self.output_len = int(output_len)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / self.rank
        self.down = nn.Conv2d(
            self.hidden_dim, self.rank, kernel_size=1, bias=False
        )
        self.up = nn.Conv2d(
            self.rank, self.output_len, kernel_size=1, bias=False
        )
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden):
        if hidden.ndim != 4 or hidden.shape[1] != self.hidden_dim:
            raise ValueError(
                "hidden must have shape [B,{},N,1], got {}".format(
                    self.hidden_dim, tuple(hidden.shape)
                )
            )
        correction = self.up(self.down(hidden)) * self.scale
        diagnostics = {
            "regression_lora_delta_abs_mean": correction.detach().abs().mean(),
            "regression_lora_delta_max_abs": correction.detach().abs().max(),
        }
        return correction, diagnostics

    def regularization_terms(self, correction):
        l2 = correction.square().mean()
        if self.output_len > 1:
            smoothness = (
                correction[:, 1:] - correction[:, :-1]
            ).square().mean()
        else:
            smoothness = l2.new_zeros(())
        return l2, smoothness


class HistoryConditionedResidualAdapter(nn.Module):
    """Predict a bounded, history-dependent residual for each node/horizon.

    A small MLP is shared across nodes and uses only causal summaries of the
    observed traffic window. A learned node gate makes the correction
    personalized while keeping the backbone input and frozen prediction head
    unchanged.
    """

    def __init__(
        self,
        num_nodes,
        input_len,
        output_len,
        hidden_dim=32,
        max_correction=0.25,
        initial_gate=0.2,
        dynamic_gate=False,
        dynamic_gate_hidden_dim=16,
        dynamic_gate_logit_bound=0.5,
        dynamic_gate_calendar=False,
    ):
        super().__init__()
        if int(num_nodes) <= 0 or int(output_len) <= 0:
            raise ValueError("num_nodes and output_len must be positive.")
        if int(input_len) < 7:
            raise ValueError("input_len must be at least 7 for history features.")
        if int(hidden_dim) <= 0 or max_correction <= 0:
            raise ValueError("hidden_dim and max_correction must be positive.")
        if not 0.0 < initial_gate < 1.0:
            raise ValueError("initial_gate must be between 0 and 1.")

        self.num_nodes = int(num_nodes)
        self.input_len = int(input_len)
        self.output_len = int(output_len)
        self.max_correction = float(max_correction)
        self.dynamic_gate_logit_bound = float(dynamic_gate_logit_bound)
        self.dynamic_gate_calendar = bool(dynamic_gate_calendar)
        if self.dynamic_gate_calendar and not dynamic_gate:
            raise ValueError("Calendar conditioning requires dynamic_gate=True.")
        self.correction_mlp = nn.Sequential(
            nn.Linear(5, int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), self.output_len),
        )
        nn.init.zeros_(self.correction_mlp[-1].weight)
        nn.init.zeros_(self.correction_mlp[-1].bias)
        gate_logit = math.log(initial_gate / (1.0 - initial_gate))
        self.node_gate_logits = nn.Parameter(
            torch.full((1, 1, self.num_nodes, 1), gate_logit)
        )
        self.dynamic_gate_mlp = (
            nn.Sequential(
                nn.Linear(
                    9 if self.dynamic_gate_calendar else 5,
                    int(dynamic_gate_hidden_dim),
                ),
                nn.GELU(),
                nn.Linear(int(dynamic_gate_hidden_dim), self.output_len),
            )
            if dynamic_gate
            else None
        )
        if self.dynamic_gate_mlp is not None:
            # Start from the existing static per-node gate, then learn bounded
            # per-window and per-horizon deviations from it.
            nn.init.zeros_(self.dynamic_gate_mlp[-1].weight)
            nn.init.zeros_(self.dynamic_gate_mlp[-1].bias)

    def history_features(self, traffic):
        if traffic.ndim != 3 or traffic.shape[1] != self.input_len:
            raise ValueError(
                "traffic must have shape [B,{},N], got {}".format(
                    self.input_len, tuple(traffic.shape)
                )
            )
        if traffic.shape[2] != self.num_nodes:
            raise ValueError(
                "Expected {} nodes, got {}".format(
                    self.num_nodes, traffic.shape[2]
                )
            )
        recent = traffic[:, -4:, :]
        recent_slope = (traffic[:, -1, :] - traffic[:, -4, :]) / 3.0
        previous_slope = (traffic[:, -4, :] - traffic[:, -7, :]) / 3.0
        acceleration = recent_slope - previous_slope
        features = torch.stack(
            [
                traffic[:, -1, :],
                recent.mean(dim=1),
                recent_slope,
                acceleration,
                traffic.std(dim=1, unbiased=False),
            ],
            dim=-1,
        )
        return features

    def forward(self, traffic, calendar=None):
        features = self.history_features(traffic)
        raw_correction = self.correction_mlp(features)
        gate_delta = None
        if self.dynamic_gate_mlp is not None:
            gate_features = features
            if self.dynamic_gate_calendar:
                if (
                    calendar is None
                    or calendar.ndim != 3
                    or calendar.shape[1] != self.num_nodes
                    or calendar.shape[2] != 2
                ):
                    raise ValueError(
                        "calendar must have shape [B,{},2] when calendar gating is enabled."
                        .format(self.num_nodes)
                    )
                day_angle = 2.0 * math.pi * calendar[..., 0]
                week_angle = 2.0 * math.pi * calendar[..., 1] / 7.0
                calendar_encoding = torch.stack(
                    [
                        torch.sin(day_angle),
                        torch.cos(day_angle),
                        torch.sin(week_angle),
                        torch.cos(week_angle),
                    ],
                    dim=-1,
                )
                gate_features = torch.cat(
                    [features, calendar_encoding], dim=-1
                )
            gate_delta = self.dynamic_gate_logit_bound * torch.tanh(
                self.dynamic_gate_mlp(gate_features)
            ).transpose(1, 2).unsqueeze(-1)
            node_gate = torch.sigmoid(self.node_gate_logits + gate_delta)
        else:
            node_gate = torch.sigmoid(self.node_gate_logits)
        correction = (
            self.max_correction
            * torch.tanh(raw_correction).transpose(1, 2).unsqueeze(-1)
            * node_gate
        )
        diagnostics = {
            "history_adapter_gate_mean": node_gate.detach().mean(),
            "history_adapter_gate_std": node_gate.detach().std(unbiased=False),
            "history_adapter_delta_abs_mean": correction.detach().abs().mean(),
            "history_adapter_delta_max_abs": correction.detach().abs().max(),
            "history_adapter_gate_delta_abs_mean": (
                gate_delta.detach().abs().mean()
                if gate_delta is not None
                else correction.new_zeros(())
            ),
        }
        return correction, diagnostics

    def regularization_terms(self, correction):
        l2 = correction.square().mean()
        if self.output_len > 1:
            smoothness = (
                correction[:, 1:] - correction[:, :-1]
            ).square().mean()
        else:
            smoothness = l2.new_zeros(())
        return l2, smoothness


def make_weak_traffic_view(x, noise_std=0.02, scale_std=0.01):
    """Create a weak view by perturbing traffic only; time features stay intact.

    x is [B, T, N, C], with traffic in channel 0 and calendar features in
    channels 1 and 2.
    """
    if x.ndim != 4 or x.shape[-1] < 1:
        raise ValueError("x must have shape [B, T, N, C].")
    if noise_std < 0 or scale_std < 0:
        raise ValueError("noise_std and scale_std must be non-negative.")

    view = x.clone()
    traffic = x[..., 0]
    local_std = traffic.std(dim=1, keepdim=True, unbiased=False).clamp_min(0.05)
    noise = torch.randn_like(traffic) * local_std * noise_std
    scale = 1.0 + torch.randn(
        traffic.shape[0], 1, traffic.shape[2],
        device=traffic.device, dtype=traffic.dtype
    ) * scale_std
    view[..., 0] = traffic * scale + noise
    return view


def traffic_pattern_aware_consistency_loss(
    context,
    context_view,
    traffic,
    max_nodes=16,
    similarity_threshold=0.85,
    temperature=0.2,
    nce_weight=0.1,
):
    """Consistency + pattern-filtered cross-view InfoNCE.

    Args:
        context/context_view: [B, D, N, 1], prompt-conditioned features entering
            the unchanged STCA module.
        traffic: original target traffic, [B, T, N].
        max_nodes: cap the number of sampled nodes per batch to bound the
            pairwise similarity matrix.
        similarity_threshold: pairs with similar first-difference shapes are
            not treated as negatives.
    """
    if context.ndim != 4 or context_view.shape != context.shape:
        raise ValueError("context and context_view must share [B, D, N, 1] shape.")
    if traffic.ndim != 3:
        raise ValueError("traffic must have shape [B, T, N].")
    if context.shape[0] != traffic.shape[0] or context.shape[2] != traffic.shape[2]:
        raise ValueError("context and traffic batch/node dimensions do not match.")
    if temperature <= 0:
        raise ValueError("temperature must be positive.")

    batch_size, d_model, num_nodes, _ = context.shape
    sampled_nodes = min(max(int(max_nodes), 1), num_nodes)
    if sampled_nodes < num_nodes:
        node_indices = torch.randperm(num_nodes, device=context.device)[:sampled_nodes]
    else:
        node_indices = torch.arange(num_nodes, device=context.device)

    z1 = context.squeeze(-1).permute(0, 2, 1)[:, node_indices, :]
    z2 = context_view.squeeze(-1).permute(0, 2, 1)[:, node_indices, :]
    z1 = F.normalize(z1.reshape(-1, d_model), dim=-1, eps=1e-8)
    z2 = F.normalize(z2.reshape(-1, d_model), dim=-1, eps=1e-8)

    # Use first differences rather than raw level to compare traffic shapes.
    selected_traffic = traffic[:, :, node_indices].permute(0, 2, 1)
    differences = selected_traffic[..., 1:] - selected_traffic[..., :-1]
    differences = differences - differences.mean(dim=-1, keepdim=True)
    pattern_norm = differences.norm(dim=-1, keepdim=True)
    valid_pattern = pattern_norm.squeeze(-1) > 1e-6
    pattern = F.normalize(differences, dim=-1, eps=1e-8).reshape(
        -1, max(traffic.shape[1] - 1, 1)
    )
    valid_pattern = valid_pattern.reshape(-1)

    count = z1.shape[0]
    positive_cosine = (z1 * z2).sum(dim=-1).clamp(-1.0, 1.0)
    positive_loss = (1.0 - positive_cosine).mean()

    if count <= 1:
        nce_loss = context.new_zeros(())
        negative_ratio = context.new_zeros(())
        valid_anchor_ratio = context.new_zeros(())
        pattern_similarity_mean = context.new_zeros(())
        negative_similarity_mean = context.new_zeros(())
        excluded_pair_ratio = context.new_zeros(())
        mean_negative_count = context.new_zeros(())
        valid_pair_count = context.new_zeros(())
    else:
        pattern_similarity = torch.matmul(pattern, pattern.transpose(0, 1))
        negative_mask = pattern_similarity < similarity_threshold
        negative_mask = negative_mask & valid_pattern[:, None] & valid_pattern[None, :]
        negative_mask.fill_diagonal_(False)

        valid_pair_mask = valid_pattern[:, None] & valid_pattern[None, :]
        valid_pair_mask.fill_diagonal_(False)
        valid_pair_count = valid_pair_mask.float().sum()
        if valid_pair_mask.any():
            pattern_similarity_mean = pattern_similarity[valid_pair_mask].mean()
            excluded_pair_ratio = (
                (valid_pair_mask & (pattern_similarity >= similarity_threshold))
                .float().sum() / valid_pair_count.clamp_min(1.0)
            )
        else:
            pattern_similarity_mean = context.new_zeros(())
            excluded_pair_ratio = context.new_zeros(())
        if negative_mask.any():
            negative_similarity_mean = pattern_similarity[negative_mask].mean()
        else:
            negative_similarity_mean = context.new_zeros(())

        valid_rows = negative_mask.any(dim=1)
        negative_ratio = negative_mask.float().sum() / float(count * (count - 1))
        valid_anchor_ratio = valid_rows.float().mean()
        mean_negative_count = negative_mask.float().sum(dim=1).mean()

        if valid_rows.any():
            identity = torch.eye(count, device=context.device, dtype=torch.bool)
            allowed = negative_mask | identity
            labels = torch.arange(count, device=context.device)

            logits_12 = torch.matmul(z1, z2.transpose(0, 1)) / temperature
            logits_12 = logits_12.masked_fill(~allowed, -1e4)
            loss_12 = F.cross_entropy(logits_12[valid_rows], labels[valid_rows])

            logits_21 = torch.matmul(z2, z1.transpose(0, 1)) / temperature
            logits_21 = logits_21.masked_fill(~allowed.transpose(0, 1), -1e4)
            loss_21 = F.cross_entropy(logits_21[valid_rows], labels[valid_rows])
            nce_loss = 0.5 * (loss_12 + loss_21)
        else:
            # If the batch contains no reliable dissimilar-pattern negatives,
            # retain the positive consistency term instead of inventing
            # potentially false negatives.
            nce_loss = context.new_zeros(())

    total_loss = positive_loss + float(nce_weight) * nce_loss
    diagnostics = {
        "cons_positive": positive_loss.detach(),
        "cons_nce": nce_loss.detach(),
        "cons_positive_cosine": positive_cosine.mean().detach(),
        "cons_negative_ratio": negative_ratio.detach(),
        "cons_valid_anchor_ratio": valid_anchor_ratio.detach(),
        "cons_pattern_similarity_mean": pattern_similarity_mean.detach(),
        "cons_negative_similarity_mean": negative_similarity_mean.detach(),
        "cons_excluded_pair_ratio": excluded_pair_ratio.detach(),
        "cons_mean_negative_count": mean_negative_count.detach(),
        "cons_valid_pair_count": valid_pair_count.detach(),
        "cons_instances": context.new_tensor(float(count)).detach(),
    }
    return total_loss, diagnostics
