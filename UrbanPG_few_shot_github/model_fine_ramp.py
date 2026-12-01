"""UrbanPG wrapper with RAMP prompt adaptation.

Only the target node/time prompts and the new RAMP prompt parameters are
trainable. The pretrained convolution, STCA module, and prediction head are
kept intact and frozen by the training runner.
"""
import torch

from model_fine import UrbanPG
from ramp_components import RAMPTemporalPrompt


class UrbanPGRAMPFT(UrbanPG):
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
        experiment="C",
        ramp_hidden_dim=64,
        ramp_rank=4,
        ramp_topk=4,
        ramp_temperature=0.2,
        ramp_bank_exclusion_steps=12,
        ramp_alpha_init=0.05,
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
        self.experiment = str(experiment).upper()
        self.ramp_prompt = RAMPTemporalPrompt(
            input_len=input_len,
            d_model=self.node_emb.shape[0],
            hidden_dim=ramp_hidden_dim,
            rank=ramp_rank,
            mode=self.experiment,
            topk=ramp_topk,
            retrieval_temperature=ramp_temperature,
            bank_exclusion_steps=ramp_bank_exclusion_steps,
            alpha_init=ramp_alpha_init,
        )

    def set_mode_bank(self, mode_bank):
        self.ramp_prompt.set_mode_bank(mode_bank)

    def _calendar_prompt(self, x):
        time_features = x[..., 1:3]
        day_index = (
            time_features[:, -1, :, 0] * self.t_emb.time
        ).long()
        week_index = time_features[:, -1, :, 1].long()
        day_index = day_index.clamp(
            0, self.t_emb.time_day1.shape[0] - 1
        )
        week_index = week_index.clamp(
            0, self.t_emb.time_week1.shape[0] - 1
        )
        day_embedding = self.t_emb.time_day1[day_index]
        week_embedding = self.t_emb.time_week1[week_index]
        return (
            day_embedding + week_embedding
        ).transpose(1, 2).unsqueeze(-1)

    def forward(
        self,
        x,
        training=False,
        return_aux=False,
        query_starts=None,
    ):
        if x.ndim != 4 or x.shape[-1] < 3:
            raise ValueError("x must have shape [B,T,N,3].")

        node_embedding_base = self.apply_rpr(
            self.node_emb.permute(1, 0), training
        ).permute(1, 0)
        node_prompt = node_embedding_base.unsqueeze(0).unsqueeze(-1).expand(
            x.shape[0], -1, -1, 1
        )

        calendar_prompt = self._calendar_prompt(x)
        frequency_residual, ramp_diagnostics = self.ramp_prompt(
            x[..., 0],
            query_starts=query_starts,
            calendar_prompt=calendar_prompt,
        )
        temporal_prompt = calendar_prompt + frequency_residual

        projected_traffic = self.conv(x[..., 0:1])
        hidden = self.st_module(
            projected_traffic,
            temporal_prompt,
            node_prompt,
            node_embedding_base,
        )
        prediction = self.regression_layer(hidden)

        if not return_aux:
            return prediction
        return prediction, {
            "node_emb_used": node_embedding_base,
            "calendar_prompt": calendar_prompt,
            "frequency_residual": frequency_residual,
            "ramp_diagnostics": ramp_diagnostics,
        }
