"""Source-only shape-pattern reliability memory for F2 weighted Sinkhorn.

Keys: source-history curve shapes learned by shape/difference-aware K-means.
Values: per-source-city, per-pattern, per-horizon-band forecast error moments.
Only source histories, source training forecasts and source labels enter this
module. No target input, pairwise cost correction, trainable prediction head,
or extra OT loss is introduced.
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F


@torch.no_grad()
def extract_shape_query(history, points=12):
    """[B,N,L,C] -> [B*N,points], using *history only*.

    Resample to a shared point count and normalize within each node/window.
    This represents shape rather than absolute traffic level. Input windows
    must cover comparable physical time spans across cities.
    """
    if history.ndim != 4 or min(history.shape) < 1 or points < 3:
        raise ValueError("Expected nonempty source history [B,N,L,C]")
    h = history.detach()[..., 0].float()
    if not torch.isfinite(h).all() or h.shape[-1] < 2:
        raise ValueError("Source history must be finite with >=2 time steps")
    h = h.reshape(-1, 1, h.shape[-1])
    if h.shape[-1] != points:
        h = F.interpolate(h, size=points, mode="linear", align_corners=True)
    h = h.squeeze(1)
    mu = h.mean(-1, keepdim=True)
    std = h.std(-1, unbiased=False, keepdim=True)
    z = (h - mu) / std.clamp_min(1e-4)
    return z.clamp(-5.0, 5.0).detach()


@torch.no_grad()
def normalized_source_error(prediction, truth, std):
    """Source-only normalized MAE for 3 equal physical-horizon bands.

    prediction/truth are physical-scale [B,N,H]; the source-city std sets
    a comparable error scale. No target-city truth is ever used.
    """
    if (prediction.ndim != 3 or prediction.shape != truth.shape or
            prediction.shape[-1] < 3 or prediction.shape[-1] % 3):
        raise ValueError("Forecast and source truth need matching [B,N,H], H divisible by 3")
    if not torch.isfinite(prediction).all() or not torch.isfinite(truth).all():
        raise ValueError("Nonfinite source predictions/truth")
    scale = torch.as_tensor(std, device=prediction.device, dtype=torch.float32).reshape(-1)
    if scale.numel() != 1 or not torch.isfinite(scale).all() or float(scale[0]) <= 0:
        raise ValueError("Expected positive finite scalar source city std")
    b, n, h = prediction.shape
    error = ((prediction.detach().float() - truth.detach().float()).abs()
             / scale[0]).reshape(b * n, 3, h // 3).mean(-1)
    return error.clamp(0, 20).detach()


def _shape_normalize(curves):
    centered = curves - curves.mean(dim=-1, keepdim=True)
    return centered / centered.std(dim=-1, unbiased=False, keepdim=True).clamp_min(1e-4)


def _shape_distance(queries, centers, curve_weight=0.5):
    """Joint cosine shape/difference dissimilarity; no future labels."""
    q = F.normalize(queries, p=2, dim=-1, eps=1e-6)
    c = F.normalize(centers, p=2, dim=-1, eps=1e-6)
    dq = F.normalize(queries[:, 1:] - queries[:, :-1], p=2, dim=-1, eps=1e-6)
    dc = F.normalize(centers[:, 1:] - centers[:, :-1], p=2, dim=-1, eps=1e-6)
    return (curve_weight * (1.0 - q @ c.T) +
            (1.0 - curve_weight) * (1.0 - dq @ dc.T)).clamp_min(0.0)


class SharedTrafficPatternValueBank:
    """Shared shape Keys and source-city-conditioned Value moments.

    Keys are learned once before transfer, then frozen so Value identities
    remain meaningful. Value evidence is updated once *after* each optimizer
    step. Support is an EMA effective count, not a count of distinct samples.
    """

    def __init__(self, patterns=16, points=12, kmeans_iters=20,
                 curve_weight=0.5, topk=4, prior=0.5, risk_temperature=1.0,
                 confidence_count=20.0, uncertainty=0.5):
        if (patterns < 2 or points < 3 or kmeans_iters < 1 or topk < 1 or
                not 0 <= curve_weight <= 1 or not 0 < prior < 1 or
                risk_temperature <= 0 or confidence_count <= 0 or uncertainty < 0):
            raise ValueError("Invalid shape-memory configuration")
        self.patterns = int(patterns)
        self.points = int(points)
        self.kmeans_iters = int(kmeans_iters)
        self.curve_weight = float(curve_weight)
        self.topk = int(topk)
        self.prior = float(prior)
        self.risk_temperature = float(risk_temperature)
        self.confidence_count = float(confidence_count)
        self.uncertainty = float(uncertainty)
        self.fitted = False
        self.centers = None
        self._snapshots = []
        self.city_values = {}
        self.feedback_steps = 0
        self.n_source_snapshots = 0
        self.n_source_patterns = 0

    @torch.no_grad()
    def observe(self, response, max_per_city=128):
        if self.fitted:
            raise RuntimeError("Shape Keys are frozen after fit")
        if response.ndim != 2 or response.shape[1] != self.points or max_per_city < 1:
            raise ValueError("Invalid source shape query")
        if not torch.isfinite(response).all():
            raise ValueError("Nonfinite shape query")
        curves = response.detach().float().cpu()
        count = min(len(curves), max_per_city)
        if count < 1:
            raise ValueError("Empty source shape query")
        ids = torch.linspace(0, len(curves) - 1, steps=count).round().long()
        self._snapshots.append(curves[ids].clone())
        self.n_source_snapshots += 1
        self.n_source_patterns += count

    @torch.no_grad()
    def fit(self):
        if self.fitted or not self._snapshots:
            raise RuntimeError("Fit exactly once after source history observations")
        samples = _shape_normalize(torch.cat(self._snapshots, 0).float())
        count = len(samples)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(20261129)
        perm = torch.randperm(count, generator=generator)
        if count < self.patterns:
            perm = perm.repeat(math.ceil(self.patterns / count))
        centers = samples[perm[:self.patterns]].clone()
        for _ in range(self.kmeans_iters):
            indices = _shape_distance(samples, centers, self.curve_weight).argmin(-1)
            sums = torch.zeros_like(centers)
            counts = torch.bincount(indices, minlength=self.patterns)
            sums.index_add_(0, indices, samples)
            updated = _shape_normalize(sums / counts.clamp_min(1).unsqueeze(-1))
            centers = torch.where(counts[:, None] > 0, updated, centers)
        self.centers = centers.detach().cpu()
        self.fitted = True
        self._snapshots.clear()
        return self.report()

    @torch.no_grad()
    def attention(self, queries, temperature=0.75):
        if not self.fitted:
            raise RuntimeError("Fit shape Keys before querying")
        if (queries.ndim != 2 or queries.shape[1] != self.points or
                not math.isfinite(temperature) or temperature <= 0):
            raise ValueError("Shape query/temperature mismatch")
        if not torch.isfinite(queries).all():
            raise ValueError("Nonfinite shape queries")
        centers = self.centers.to(queries.device, dtype=torch.float32)
        scores = -_shape_distance(_shape_normalize(queries.detach().float()),
                                  centers, self.curve_weight) / temperature
        k = min(self.topk, self.patterns)
        if k < self.patterns:
            ids = scores.topk(k, dim=-1).indices
            mask = torch.zeros_like(scores, dtype=torch.bool)
            mask.scatter_(1, ids, True)
            scores = scores.masked_fill(~mask, float("-inf"))
        return scores.softmax(-1).detach()

    @torch.no_grad()
    def reliability(self, queries, city, temperature=0.75):
        """[N] source atom reliability readout from its city's Value table."""
        att = self.attention(queries, temperature)
        city = str(city)
        if city not in self.city_values:
            r = torch.full((len(att),), self.prior, device=att.device)
            return r, att
        stats = self.city_values[city]
        mu = stats["mean"].to(att.device)
        var = stats["var"].to(att.device)
        support = stats["support"].to(att.device)
        risk = mu + self.uncertainty * torch.sqrt(
            var.clamp_min(0) / support.clamp_min(1.0))
        # Old exp(-risk) compressed typical normalized source errors
        # (~0.1-0.3) into almost identical scores (~0.7-0.9).
        # OT redistributes mass *within* each source city, so recover
        # pattern-level contrast relative to that city's observed risks.
        # Preserve the original absolute-error reliability as an anchor:
        # identical-risk patterns must retain their previous score.
        active = support > 1e-8
        count = active.sum().clamp_min(1)
        risk_center = (risk * active).sum() / count
        risk_spread = torch.sqrt(
            (((risk - risk_center) * active).square().sum() / count)
            .clamp_min(0.0)
        ).clamp_min(0.03)
        contrast = torch.sigmoid(
            (risk_center - risk) / (risk_spread * self.risk_temperature))
        absolute = torch.exp(-risk / self.risk_temperature)
        observed = (absolute * (0.5 + contrast)).clamp(0, 1)
        confidence = support / (support + self.confidence_count)
        value = self.prior * (1 - confidence) + confidence * observed
        band_r = (att[:, None, :] * value[None, :, :]).sum(-1)
        return band_r.mean(-1).clamp(0, 1).detach(), att

    @torch.no_grad()
    def update_values(self, records, momentum=0.08):
        if not self.fitted or not records or not 0 < momentum <= 1:
            raise ValueError("Fit bank and provide source feedback and valid EMA momentum")
        summaries = []
        for record in records:
            city = str(record["city"])
            num = record["q_num"].detach().float().cpu()
            squared = record["q_sq"].detach().float().cpu()
            den = record["q_den"].detach().float().cpu()
            den_sq = record["q_den_sq"].detach().float().cpu()
            expected = (3, self.patterns)
            if any(x.shape != expected for x in (num, squared, den, den_sq)):
                raise ValueError("Source feedback has wrong [3,K] shape")
            if not all(torch.isfinite(x).all() for x in (num, squared, den, den_sq)):
                raise ValueError("Nonfinite source Value feedback")
            if (den < 0).any() or (den_sq < 0).any() or (num < 0).any():
                raise ValueError("Invalid nonnegative source Value moments")
            active = den > 1e-8
            obs_mu = num / den.clamp_min(1e-8)
            obs_var = (squared / den.clamp_min(1e-8) - obs_mu.square()).clamp_min(0)
            obs_support = den.square() / den_sq.clamp_min(1e-8)
            if city not in self.city_values:
                self.city_values[city] = {
                    "mean": obs_mu.clone(), "var": obs_var.clone(),
                    "support": obs_support.clone(),
                }
            else:
                state = self.city_values[city]
                old_mu = state["mean"]
                old_var = state["var"]
                new_mu = (1 - momentum) * old_mu + momentum * obs_mu
                new_second = ((1 - momentum) * (old_var + old_mu.square()) +
                              momentum * (obs_var + obs_mu.square()))
                # A formerly unseen pattern receives its first observed
                # moments directly. Otherwise EMA from an all-zero placeholder
                # would underestimate its error and inflate reliability.
                newly_active = active & (state["support"] <= 1e-8)
                state["mean"] = torch.where(
                    newly_active, obs_mu, torch.where(active, new_mu, old_mu))
                state["var"] = torch.where(
                    newly_active, obs_var,
                    torch.where(active,
                        (new_second - new_mu.square()).clamp_min(0), old_var))
                state["support"] = torch.where(
                    newly_active, obs_support,
                    torch.where(active,
                        (1 - momentum) * state["support"] + momentum * obs_support,
                        state["support"]))
            summaries.append({
                "city": city, "active_patterns": int(active[0].sum()),
                "error_mean": float(obs_mu[active].mean()) if bool(active.any()) else None,
                "support_mean": float(obs_support[active].mean()) if bool(active.any()) else None,
            })
        self.feedback_steps += 1
        return {"step": self.feedback_steps, "cities": len(records),
                "city_feedback": summaries,
                "value_cities": sorted(self.city_values.keys())}

    def state_dict(self):
        if not self.fitted:
            raise RuntimeError("Cannot save an unfitted bank")
        return {
            "patterns": self.patterns, "points": self.points,
            "curve_weight": self.curve_weight, "topk": self.topk,
            "centers": self.centers.clone(),
            "city_values": {city: {k: t.clone() for k, t in v.items()}
                            for city, v in self.city_values.items()},
            "feedback_steps": self.feedback_steps,
            "n_source_snapshots": self.n_source_snapshots,
            "n_source_patterns": self.n_source_patterns,
            "source_only": True,
        }

    def report(self):
        return {
            "source_only": True, "key_type": "history_shape_and_first_difference",
            "key_update": "shape_kmeans_then_frozen",
            "value_type": "city_conditioned_mean_variance_effective_count",
            "patterns": self.patterns, "shape_points": self.points,
            "snapshots": self.n_source_snapshots,
            "observed_atoms": self.n_source_patterns,
        }


def _ess(mass):
    a = mass.detach().float()
    return float(1.0 / (len(a) * a.square().sum().clamp_min(1e-12)))


@torch.no_grad()
def build_source_reliability_mass(alpha, source_query, source_errors, source_city,
                                  bank, temperature=0.75, mass_strength=0.35,
                                  minimum_gate=0.15):
    """Return (alpha_new, diagnostics, feedback); no target input anywhere.

    F2's OT cost and target marginal are intentionally left untouched.
    """
    if (alpha.ndim != 1 or source_query.ndim != 2 or
            source_query.shape[0] != len(alpha) or
            source_errors.shape != (len(alpha), 3) or
            not 0 <= mass_strength <= 1 or not 0 < minimum_gate <= 1):
        raise ValueError("F2 source OT mass / source shape / errors do not align")
    if not all(torch.isfinite(x).all() for x in (alpha, source_query, source_errors)):
        raise ValueError("Nonfinite reliability gate inputs")
    if bool((alpha < 0).any()) or not torch.isclose(alpha.sum(), alpha.new_tensor(1), atol=1e-5):
        raise ValueError("F2 alpha must be a normalized nonnegative marginal")
    # F2 alpha and the reliability lookup must share a device. Dataset
    # batches may leave source histories/errors on CPU while OT alpha is on CUDA.
    source_query = source_query.to(device=alpha.device)
    source_errors = source_errors.to(device=alpha.device)
    r, a = bank.reliability(source_query, city=source_city, temperature=temperature)
    gate = minimum_gate + (1 - minimum_gate) * r
    multiplier = (1 - mass_strength) + mass_strength * gate
    alpha_new = alpha.detach().float() * multiplier
    alpha_new = (alpha_new / alpha_new.sum().clamp_min(1e-12)).to(alpha.dtype).detach()

    errors = source_errors.detach().float()
    weights = a[:, None, :]
    feedback = {
        "city": str(source_city),
        "q_num": (weights * errors[:, :, None]).sum(0).cpu(),
        "q_sq": (weights * errors[:, :, None].square()).sum(0).cpu(),
        "q_den": a.sum(0).repeat(3, 1).cpu(),
        "q_den_sq": a.square().sum(0).repeat(3, 1).cpu(),
    }
    centered_r = r - r.mean()
    centered_error = errors.mean(-1) - errors.mean()
    correlation = (
        (centered_r * centered_error).sum() /
        (centered_r.square().sum().sqrt() *
         centered_error.square().sum().sqrt()).clamp_min(1e-8)
    )
    diag = {
        "source_only": True, "target_queries": 0,
        "pair_cost_modified": False, "beta_modified": False,
        "source_city": str(source_city), "source_atoms": len(alpha),
        "mass_strength": float(mass_strength),
        "reliability_mean": float(r.mean()),
        "reliability_min": float(r.min()),
        "reliability_max": float(r.max()),
        "source_error_mean": float(errors.mean()),
        "reliability_error_correlation": float(correlation),
        "alpha_l1_shift": float((alpha_new.float() - alpha.detach().float()).abs().sum()),
        "alpha_ess_before": _ess(alpha),
        "alpha_ess_after": _ess(alpha_new),
        "alpha_max_before": float(alpha.max()),
        "alpha_max_after": float(alpha_new.max()),
        "attention_occupied_patterns": int((a.sum(0) > 1e-4).sum()),
    }
    return alpha_new, diag, feedback
