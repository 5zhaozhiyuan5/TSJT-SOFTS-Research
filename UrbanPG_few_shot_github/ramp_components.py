"""RAMP components for target-city UrbanPG prompt adaptation.

The mode bank is built strictly from target-city TRAIN histories. It stores no
future labels. Training queries exclude temporally overlapping bank windows;
validation/test queries retrieve only from the frozen train-only bank.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _spectrum_parts(signal):
    """Return normalized complex spectrum and per-node spectral statistics.

    Args:
        signal: [B, T, N] traffic.
    Returns:
        spectrum: [B, F, N] complex tensor.
        raw_spectrum: [B, N, 2F] real/imaginary descriptor.
        entropy: [B, N, 1] normalized spectral entropy.
        log_energy: [B, N, 1] log RMS energy.
    """
    if signal.ndim != 3:
        raise ValueError("signal must have shape [B,T,N].")
    centered = signal - signal.mean(dim=1, keepdim=True)
    energy = torch.sqrt(centered.square().mean(dim=1, keepdim=True) + 1e-8)
    normalized = centered / energy.clamp_min(1e-6)
    spectrum = torch.fft.rfft(normalized, dim=1, norm="ortho")
    power = spectrum.abs().square()
    probability = power / power.sum(dim=1, keepdim=True).clamp_min(1e-8)
    bins = int(spectrum.shape[1])
    entropy = -(
        probability * torch.log(probability.clamp_min(1e-8))
    ).sum(dim=1, keepdim=True)
    entropy = entropy / math.log(max(bins, 2))
    raw_spectrum = torch.cat(
        [spectrum.real, spectrum.imag], dim=1
    ).permute(0, 2, 1)
    log_energy = torch.log1p(energy).permute(0, 2, 1)
    return (
        spectrum,
        raw_spectrum,
        entropy.permute(0, 2, 1),
        log_energy,
    )


def extract_traffic_descriptors(traffic):
    """Extract global and multi-scale descriptors from [B,T,N] traffic.

    The multi-scale descriptor combines:
      * full-window spectrum,
      * recent-half spectrum,
      * first-difference spectrum,
      * normalized end-to-end slope.

    Spectral real/imaginary parts preserve phase. Each spectrum is normalized
    by its own local RMS; absolute energy is retained as a separate statistic.
    """
    if traffic.ndim != 3:
        raise ValueError("traffic must have shape [B,T,N].")
    if traffic.shape[1] < 4:
        raise ValueError("RAMP requires at least four history steps.")

    full = _spectrum_parts(traffic)
    recent_len = max(4, int(traffic.shape[1]) // 2)
    recent = _spectrum_parts(traffic[:, -recent_len:, :])
    difference = traffic[:, 1:, :] - traffic[:, :-1, :]
    diff = _spectrum_parts(difference)

    full_spectrum, full_raw, full_entropy, full_log_energy = full
    recent_spectrum, recent_raw, recent_entropy, recent_log_energy = recent
    diff_spectrum, diff_raw, diff_entropy, diff_log_energy = diff

    slope = (
        (traffic[:, -1, :] - traffic[:, 0, :])
        / float(max(int(traffic.shape[1]) - 1, 1))
    )
    full_energy = torch.expm1(full_log_energy).clamp_min(0.0)
    slope_norm = (
        slope.unsqueeze(-1)
        / full_energy.clamp_min(1e-6)
    )

    global_descriptor = torch.cat(
        [full_raw, full_entropy, full_log_energy], dim=-1
    )
    multi_descriptor = torch.cat(
        [
            global_descriptor,
            recent_raw,
            recent_entropy,
            diff_raw,
            diff_entropy,
            slope_norm,
        ],
        dim=-1,
    )

    return {
        "global_descriptor": global_descriptor,
        "multi_descriptor": multi_descriptor,
        "full_spectrum": full_spectrum,
        "full_entropy": full_entropy,
        "full_log_energy": full_log_energy,
        "recent_spectrum": recent_spectrum,
        "recent_entropy": recent_entropy,
        "recent_log_energy": recent_log_energy,
        "diff_spectrum": diff_spectrum,
        "diff_entropy": diff_entropy,
        "diff_log_energy": diff_log_energy,
        "slope_norm": slope_norm,
    }


@torch.no_grad()
def build_train_mode_bank(train_histories, train_starts):
    """Build a train-only retrieval bank from historical traffic windows.

    No target labels or validation/test observations are accepted.
    """
    if train_histories.ndim != 3:
        raise ValueError("train_histories must have shape [M,T,N].")
    if train_starts.ndim != 1 or train_starts.shape[0] != train_histories.shape[0]:
        raise ValueError("train_starts must contain one start index per train window.")
    if train_histories.shape[0] < 2:
        raise ValueError("At least two train windows are required for retrieval.")

    descriptors = extract_traffic_descriptors(train_histories.float())
    global_values = descriptors["global_descriptor"].detach()
    multi_values = descriptors["multi_descriptor"].detach()
    if not torch.isfinite(global_values).all() or not torch.isfinite(multi_values).all():
        raise FloatingPointError("Non-finite values found while building RAMP mode bank.")

    return {
        "global_keys": F.normalize(global_values, dim=-1, eps=1e-8),
        "global_values": global_values,
        "multi_keys": F.normalize(multi_values, dim=-1, eps=1e-8),
        "multi_values": multi_values,
        "starts": train_starts.long(),
    }


class DynamicFrequencyMask(nn.Module):
    """Generate a per-sample, per-node soft mask for one frequency scale."""

    def __init__(self, num_bins, hidden_dim=16, initial_keep=0.82):
        super().__init__()
        if num_bins <= 0 or not 0.0 < initial_keep < 1.0:
            raise ValueError("Invalid frequency-mask configuration.")
        self.num_bins = int(num_bins)
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.num_bins),
        )
        nn.init.zeros_(self.net[-1].weight)
        initial_logit = math.log(initial_keep / (1.0 - initial_keep))
        nn.init.constant_(self.net[-1].bias, initial_logit)

    def forward(self, entropy, log_energy):
        statistics = torch.cat([entropy, log_energy], dim=-1)
        return torch.sigmoid(self.net(statistics))


class RAMPTemporalPrompt(nn.Module):
    """Retrieval-aware multi-scale low-rank residual for UrbanPG's time prompt.

    Supported experiment modes:
      A / multiscale_lowrank: multi-scale frequency + low-rank prompt.
      B / retrieval_lowrank: global frequency retrieval + low-rank prompt.
      C / ramp_full: multi-scale frequency + retrieval + reliability gate.
    """

    MODES = {
        "A": "multiscale_lowrank",
        "B": "retrieval_lowrank",
        "C": "ramp_full",
        "multiscale_lowrank": "multiscale_lowrank",
        "retrieval_lowrank": "retrieval_lowrank",
        "ramp_full": "ramp_full",
    }

    def __init__(
        self,
        input_len,
        d_model=256,
        hidden_dim=64,
        rank=4,
        mode="ramp_full",
        topk=4,
        retrieval_temperature=0.2,
        bank_exclusion_steps=None,
        alpha_init=0.05,
        initial_frequency_keep=0.82,
    ):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError("Unknown RAMP mode: {}".format(mode))
        if input_len < 4:
            raise ValueError("RAMP requires input_len >= 4.")
        if rank <= 0 or rank > d_model:
            raise ValueError("rank must be in [1, d_model].")
        if topk <= 0 or retrieval_temperature <= 0:
            raise ValueError("topk and retrieval_temperature must be positive.")
        if not 0.0 <= alpha_init < 0.1:
            raise ValueError("alpha_init must be in [0, 0.1).")

        self.input_len = int(input_len)
        self.d_model = int(d_model)
        self.rank = int(rank)
        self.mode = self.MODES[mode]
        self.topk = int(topk)
        self.retrieval_temperature = float(retrieval_temperature)
        self.bank_exclusion_steps = (
            self.input_len if bank_exclusion_steps is None
            else int(bank_exclusion_steps)
        )
        if self.bank_exclusion_steps < self.input_len:
            raise ValueError(
                "bank_exclusion_steps must be >= input_len to prevent overlapping-history retrieval."
            )
        self.use_multiscale = self.mode in ("multiscale_lowrank", "ramp_full")
        self.use_retrieval = self.mode in ("retrieval_lowrank", "ramp_full")
        self.mode_bank = None

        full_bins = self.input_len // 2 + 1
        recent_len = max(4, self.input_len // 2)
        recent_bins = recent_len // 2 + 1
        diff_bins = (self.input_len - 1) // 2 + 1

        self.freq_selectors = nn.ModuleDict({
            "full": DynamicFrequencyMask(
                full_bins, initial_keep=initial_frequency_keep
            )
        })
        if self.use_multiscale:
            self.freq_selectors["recent"] = DynamicFrequencyMask(
                recent_bins, initial_keep=initial_frequency_keep
            )
            self.freq_selectors["diff"] = DynamicFrequencyMask(
                diff_bins, initial_keep=initial_frequency_keep
            )

        global_dim = 2 * full_bins + 2
        multi_dim = (
            global_dim
            + 2 * recent_bins + 1
            + 2 * diff_bins + 1
            + 1
        )
        self.prompt_feature_dim = multi_dim if self.use_multiscale else global_dim
        coeff_input_dim = self.prompt_feature_dim
        if self.use_retrieval:
            coeff_input_dim = 2 * self.prompt_feature_dim + 1

        self.coeff_mlp = nn.Sequential(
            nn.Linear(coeff_input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, self.rank),
        )
        nn.init.normal_(self.coeff_mlp[-1].weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.coeff_mlp[-1].bias)

        self.prompt_basis = nn.Parameter(torch.empty(self.rank, self.d_model))
        nn.init.orthogonal_(self.prompt_basis)

        # Only the complete RAMP arm adds a learned reliability gate. Arms A
        # and B isolate multi-scale or retrieval contributions without it.
        self.use_reliability_gate = self.mode == "ramp_full"
        if self.use_reliability_gate:
            self.gate_mlp = nn.Sequential(
                nn.Linear(3, 16),
                nn.GELU(),
                nn.Linear(16, 1),
            )
            nn.init.normal_(self.gate_mlp[-1].weight, mean=0.0, std=1e-2)
            nn.init.constant_(self.gate_mlp[-1].bias, -1.5)

        ratio = max(min(alpha_init / 0.1, 0.999), 1e-4)
        self.alpha_raw = nn.Parameter(
            torch.tensor(math.atanh(ratio), dtype=torch.float32)
        )

    def set_mode_bank(self, mode_bank):
        if not self.use_retrieval:
            self.mode_bank = None
            return
        required = {
            "global_keys", "global_values", "multi_keys",
            "multi_values", "starts",
        }
        missing = required.difference(mode_bank)
        if missing:
            raise ValueError("RAMP mode bank missing keys: {}".format(sorted(missing)))
        self.mode_bank = {
            key: value.detach()
            for key, value in mode_bank.items()
        }
        if self.mode_bank["starts"].ndim != 1:
            raise ValueError("RAMP bank starts must be one-dimensional.")

    @staticmethod
    def _filtered_raw(spectrum, mask):
        filtered = spectrum * mask.transpose(1, 2)
        return torch.cat(
            [filtered.real, filtered.imag], dim=1
        ).permute(0, 2, 1)

    def _prompt_features(self, descriptors):
        full_mask = self.freq_selectors["full"](
            descriptors["full_entropy"],
            descriptors["full_log_energy"],
        )
        full_filtered = self._filtered_raw(
            descriptors["full_spectrum"], full_mask
        )
        global_prompt = torch.cat(
            [
                full_filtered,
                descriptors["full_entropy"],
                descriptors["full_log_energy"],
            ],
            dim=-1,
        )
        diagnostics = {
            "ramp_full_mask_mean": full_mask.detach().mean(),
            "ramp_full_mask_std": full_mask.detach().std(unbiased=False),
        }

        if not self.use_multiscale:
            return global_prompt, diagnostics

        recent_mask = self.freq_selectors["recent"](
            descriptors["recent_entropy"],
            descriptors["recent_log_energy"],
        )
        diff_mask = self.freq_selectors["diff"](
            descriptors["diff_entropy"],
            descriptors["diff_log_energy"],
        )
        recent_filtered = self._filtered_raw(
            descriptors["recent_spectrum"], recent_mask
        )
        diff_filtered = self._filtered_raw(
            descriptors["diff_spectrum"], diff_mask
        )
        multi_prompt = torch.cat(
            [
                global_prompt,
                recent_filtered,
                descriptors["recent_entropy"],
                diff_filtered,
                descriptors["diff_entropy"],
                descriptors["slope_norm"],
            ],
            dim=-1,
        )
        diagnostics.update({
            "ramp_recent_mask_mean": recent_mask.detach().mean(),
            "ramp_recent_mask_std": recent_mask.detach().std(unbiased=False),
            "ramp_diff_mask_mean": diff_mask.detach().mean(),
            "ramp_diff_mask_std": diff_mask.detach().std(unbiased=False),
            "ramp_global_feature_norm": global_prompt.detach().norm(dim=-1).mean(),
            "ramp_recent_feature_norm": recent_filtered.detach().norm(dim=-1).mean(),
            "ramp_diff_feature_norm": diff_filtered.detach().norm(dim=-1).mean(),
        })
        return multi_prompt, diagnostics

    def _retrieve(self, query_descriptor, query_starts=None):
        if self.mode_bank is None:
            raise RuntimeError(
                "Retrieval is enabled but no train-only RAMP mode bank was set."
            )

        bank = self.mode_bank
        if self.use_multiscale:
            bank_keys = bank["multi_keys"]
            bank_values = bank["multi_values"]
        else:
            bank_keys = bank["global_keys"]
            bank_values = bank["global_values"]

        query_keys = F.normalize(query_descriptor, dim=-1, eps=1e-8)
        # [B,N,M], matching each node only against the same node in other windows.
        similarity = torch.einsum("bnf,mnf->bnm", query_keys, bank_keys)
        exclusion_ratio = similarity.new_zeros(())
        valid_bank_count = similarity.new_full(
            (query_descriptor.shape[0],), int(bank_keys.shape[0])
        )

        if query_starts is not None:
            query_starts = query_starts.to(
                device=similarity.device, dtype=bank["starts"].dtype
            ).reshape(-1)
            if query_starts.shape[0] != query_descriptor.shape[0]:
                raise ValueError("query_starts batch dimension does not match query.")
            # Exclude all train windows sharing observed history timestamps.
            overlap = (
                query_starts[:, None] - bank["starts"][None, :]
            ).abs() < self.bank_exclusion_steps
            similarity = similarity.masked_fill(
                overlap[:, None, :], -1e4
            )
            exclusion_ratio = overlap.float().mean()
            valid_bank_count = (~overlap).sum(dim=-1)

        k = min(self.topk, int(bank_keys.shape[0]))
        top_similarity, top_indices = torch.topk(
            similarity, k=k, dim=-1
        )
        valid_slots = top_similarity > -1e3
        weights = torch.softmax(
            top_similarity / self.retrieval_temperature, dim=-1
        ) * valid_slots.to(top_similarity.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        # Gather node-specific values: [M,N,F] -> [B,N,K,F].
        bank_values_by_node = bank_values.permute(1, 0, 2)
        gather_indices = top_indices.permute(1, 0, 2).unsqueeze(-1)
        gather_indices = gather_indices.expand(
            -1, -1, -1, bank_values.shape[-1]
        )
        expanded_values = bank_values_by_node.unsqueeze(1).expand(
            -1, query_descriptor.shape[0], -1, -1
        )
        selected_values = torch.gather(
            expanded_values, dim=2, index=gather_indices
        ).permute(1, 0, 2, 3)

        retrieved = (
            selected_values * weights.unsqueeze(-1)
        ).sum(dim=2)
        entropy = -(
            weights * torch.log(weights.clamp_min(1e-8))
        ).sum(dim=-1)
        normalized_entropy = entropy / math.log(max(k, 2))
        top1 = torch.where(
            valid_slots[..., 0],
            top_similarity[..., 0],
            torch.zeros_like(top_similarity[..., 0]),
        )
        similarity_quality = ((top1 + 1.0) * 0.5).clamp(0.0, 1.0)
        confidence = (
            similarity_quality * (1.0 - normalized_entropy).clamp(0.0, 1.0)
        ).unsqueeze(-1)
        available = (valid_bank_count > 0).view(-1, 1, 1)
        confidence = confidence * available.to(confidence.dtype)

        diagnostics = {
            "ramp_retrieval_top1_similarity": top1.detach().mean(),
            "ramp_retrieval_topk_similarity": (
                top_similarity.masked_fill(~valid_slots, 0.0).sum()
                / valid_slots.float().sum().clamp_min(1.0)
            ).detach(),
            "ramp_retrieval_top1_weight": weights[..., 0].detach().mean(),
            "ramp_retrieval_entropy": normalized_entropy.detach().mean(),
            "ramp_retrieval_confidence": confidence.detach().mean(),
            "ramp_retrieval_excluded_fraction": exclusion_ratio.detach(),
            "ramp_retrieval_valid_bank_mean": valid_bank_count.float().detach().mean(),
            "ramp_retrieval_valid_query_ratio": available.float().detach().mean(),
        }
        return retrieved, confidence, diagnostics

    def forward(self, traffic, query_starts=None, calendar_prompt=None):
        if traffic.ndim != 3 or traffic.shape[1] != self.input_len:
            raise ValueError(
                "traffic must have shape [B,{},N], got {}".format(
                    self.input_len, tuple(traffic.shape)
                )
            )
        descriptors = extract_traffic_descriptors(traffic)
        prompt_features, diagnostics = self._prompt_features(descriptors)

        gate_statistics = [
            descriptors["full_entropy"],
            descriptors["full_log_energy"],
        ]
        coeff_features = prompt_features
        retrieval_diagnostics = {}
        if self.use_retrieval:
            retrieval_descriptor = (
                descriptors["multi_descriptor"]
                if self.use_multiscale
                else descriptors["global_descriptor"]
            )
            retrieved, confidence, retrieval_diagnostics = self._retrieve(
                retrieval_descriptor, query_starts=query_starts
            )
            coeff_features = torch.cat(
                [prompt_features, retrieved, confidence], dim=-1
            )
            gate_statistics.append(confidence)

        if self.use_reliability_gate:
            gate_input = torch.cat(gate_statistics, dim=-1)
            gate = torch.sigmoid(self.gate_mlp(gate_input))
        else:
            gate = torch.ones_like(descriptors["full_entropy"])
        coefficients = self.coeff_mlp(coeff_features)
        low_rank_residual = torch.matmul(coefficients, self.prompt_basis)
        alpha = 0.1 * torch.tanh(self.alpha_raw)
        delta = (
            alpha * gate * low_rank_residual
        ).permute(0, 2, 1).unsqueeze(-1)

        diagnostics.update(retrieval_diagnostics)
        diagnostics.update({
            "ramp_gate_mean": gate.detach().mean(),
            "ramp_gate_std": gate.detach().std(unbiased=False),
            "ramp_alpha": alpha.detach(),
            "ramp_lowrank_coeff_norm": coefficients.detach().norm(dim=-1).mean(),
            "ramp_basis_norm": self.prompt_basis.detach().norm(),
            "ramp_delta_norm": delta.detach().square().mean().sqrt(),
            "ramp_prompt_feature_norm": prompt_features.detach().norm(dim=-1).mean(),
        })
        if calendar_prompt is not None:
            calendar_norm = calendar_prompt.detach().float().square().mean().sqrt()
            delta_norm = delta.detach().float().square().mean().sqrt()
            diagnostics["ramp_calendar_prompt_norm"] = calendar_norm
            diagnostics["ramp_prompt_ratio"] = delta_norm / (calendar_norm + 1e-8)

        return delta, diagnostics
