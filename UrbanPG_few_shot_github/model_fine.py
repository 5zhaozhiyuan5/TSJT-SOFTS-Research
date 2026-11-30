from time import sleep
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def modulate(x, scale, shift):
    return x * (1 + scale) + shift


class LayerNorm(nn.Module):
    def __init__(self, eps=1e-5):
        super(LayerNorm, self).__init__()
        self.eps = eps

    def forward(self, input):
        mean = input.mean(dim=(1, 2), keepdim=True)
        variance = input.var(dim=(1, 2), unbiased=False, keepdim=True)
        input = (input - mean) / torch.sqrt(variance + self.eps)
        return input

    
class DLGA(nn.Module): 
    def __init__(self, d_model):
        super(DLGA, self).__init__()

        self.d_model = d_model

        self.qkv = nn.Sequential(
            nn.Conv2d(d_model, d_model*3, (1, 1)),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        self.concat = nn.Sequential(
            nn.Conv2d(d_model, d_model, (1, 1)),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
    
    def forward(self, input, t_emb, node_emb):
        #  input : [B, d_model, num_nodes, seq_length]
        #  node_emb : [d_model, num_nodes]
        query, key, value = self.qkv(input).chunk(3, dim=1)

        query = query.permute(0,3,2,1) 
        key = key.permute(0,3,2,1)      
        value = value.permute(0,3,2,1)

        query = torch.softmax(query / math.sqrt(self.d_model), dim=-1)
        key = torch.softmax(key / math.sqrt(self.d_model), dim=-1)
        t_emb_k = torch.softmax(t_emb.permute(0,3,2,1) / math.sqrt(self.d_model), dim=-1)
        node_emb_k = torch.softmax(node_emb.t() / math.sqrt(self.d_model), dim=-1)
        
        kv = torch.einsum("btnx, btny->btxy", key, value)
        node_emb_v = torch.einsum("nx, btny->btxy", node_emb_k, value)
        t_emb_v = torch.einsum("btnx, btny->btxy", t_emb_k, value)

        out = torch.einsum("btnx, btxy->btny", query, (kv + node_emb_v + t_emb_v))

        out = self.concat(out.permute(0,3,2,1))
        # x :  [B, d_model, num_nodes, seq_length]
        return out
    

class ST_Encoder(nn.Module):
    def __init__(self, d_model):
        "Take in model size and number of heads."
        super(ST_Encoder, self).__init__()
        self.d_model = d_model

        self.attn = DLGA(
            d_model
        )
        self.mlp = nn.Sequential(
            nn.Conv2d(d_model, d_model*2, (1, 1)),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Conv2d(d_model*2, d_model, (1, 1)),
            nn.Dropout(0.1)
        )
        self.norm1 = LayerNorm()
        self.norm2 = LayerNorm()
        
    def forward(self, x, tem_emb, node_emb, node_emb2):
        x = x + tem_emb * self.attn(modulate(self.norm1(x), tem_emb, node_emb), tem_emb, node_emb2)
        x = x + tem_emb * self.mlp(modulate(self.norm2(x), tem_emb, node_emb))
        return x 


class TemporalEmbedding(nn.Module):
    def __init__(self, features, time=288, day=7):
        super(TemporalEmbedding, self).__init__()

        self.time = time
        # temporal embeddings
        self.time_day1 = nn.Parameter(torch.empty(time, features))
        nn.init.xavier_uniform_(self.time_day1)
        self.time_week1 = nn.Parameter(torch.empty(day, features))
        nn.init.xavier_uniform_(self.time_week1)


    def forward(self, x):
        b,t,n,_ = x.shape
        day_emb = x[..., 0]  
        week_emb = x[..., 1]

        time_day = self.time_day1[
            (day_emb[:, -1, :] * self.time).type(torch.LongTensor)
        ]  
        time_week = self.time_week1[
            (week_emb[:, -1, :]).type(torch.LongTensor)
        ]  

        tem_emb = (time_day + time_week).transpose(1, 2).unsqueeze(-1)
        return tem_emb
    

class DynamicTrafficPrompt(nn.Module):
    """Multi-scale traffic-state encoder + learnable pattern memory + dynamic prompt.

    Input x: [B,T,N,3], with traffic in channel 0.
    Base node embeddings: [N,D].
    Output residual prompts: [B,N,D].
    """

    def __init__(self, d_model=256, state_dim=128, memory_size=8, memory_heads=4,
                 dropout=0.1, init_prompt_scale=0.25):
        super().__init__()
        if memory_size < 2:
            raise ValueError("memory_size must be at least 2")
        if state_dim < 16:
            raise ValueError("state_dim must be at least 16")
        if memory_heads < 1 or d_model % memory_heads != 0:
            raise ValueError("d_model must be divisible by memory_heads")
        self.d_model = int(d_model)
        self.state_dim = int(state_dim)
        self.memory_size = int(memory_size)
        self.memory_heads = int(memory_heads)
        self.head_dim = self.d_model // self.memory_heads

        # Two temporal receptive fields capture local fluctuations and slower
        # traffic evolution. The input explicitly contains level, first and
        # second differences; no future labels are read.
        self.local_encoder = nn.Sequential(
            nn.Conv1d(3, state_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(state_dim, state_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.dilated_encoder = nn.Sequential(
            nn.Conv1d(3, state_dim, kernel_size=3, padding=2, dilation=2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(state_dim, state_dim, kernel_size=3, padding=2, dilation=2),
            nn.GELU(),
        )
        self.temporal_fusion = nn.Sequential(
            nn.Conv1d(state_dim * 2, state_dim, kernel_size=1),
            nn.GELU(),
        )
        self.temporal_score = nn.Conv1d(state_dim, 1, kernel_size=1)
        self.state_projection = nn.Sequential(
            nn.Linear(state_dim, d_model),
            nn.LayerNorm(d_model),
        )

        # Node-conditioned query retrieves reusable traffic patterns.
        self.query_projection = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.memory_keys = nn.Parameter(torch.empty(memory_size, memory_heads, self.head_dim))
        self.memory_values = nn.Parameter(torch.empty(memory_size, memory_heads, self.head_dim))
        # Queries are LayerNorm-scaled; a wider key initialization avoids a
        # near-uniform memory softmax at initialization.
        nn.init.normal_(self.memory_keys, mean=0.0, std=0.75)
        nn.init.xavier_uniform_(self.memory_values.reshape(memory_size, d_model))

        self.gate = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.Sigmoid(),
        )
        self.prompt_projection = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.prompt_norm = nn.LayerNorm(d_model)
        self.prompt_scale = nn.Parameter(torch.tensor(float(init_prompt_scale)))
        self.last_diagnostics = {}

    def forward(self, x, base_node_embeddings):
        if x.ndim != 4 or x.shape[-1] < 1:
            raise ValueError(f"DTPP expects x=[B,T,N,C], got {tuple(x.shape)}")
        batch, steps, nodes = x.shape[:3]
        if base_node_embeddings.shape != (nodes, self.d_model):
            raise ValueError(
                f"Expected base node embeddings {(nodes, self.d_model)}, "
                f"got {tuple(base_node_embeddings.shape)}"
            )
        traffic = x[..., 0].permute(0, 2, 1).contiguous()  # [B,N,T]
        first = torch.diff(traffic, dim=-1, prepend=traffic[..., :1])
        second = torch.diff(first, dim=-1, prepend=first[..., :1])
        features = torch.stack((traffic, first, second), dim=2)
        features = features.reshape(batch * nodes, 3, steps)

        local = self.local_encoder(features)
        dilated = self.dilated_encoder(features)
        fused = self.temporal_fusion(torch.cat((local, dilated), dim=1))
        temporal_weights = torch.softmax(self.temporal_score(fused).squeeze(1), dim=-1)
        pooled = torch.sum(fused * temporal_weights.unsqueeze(1), dim=-1)
        state = self.state_projection(pooled).reshape(batch, nodes, self.d_model)

        base = base_node_embeddings.unsqueeze(0).expand(batch, -1, -1)
        query = self.query_projection(torch.cat((state, base), dim=-1))
        query_heads = query.reshape(batch, nodes, self.memory_heads, self.head_dim)
        logits = torch.einsum("bnhd,mhd->bnhm", query_heads, self.memory_keys)
        logits = logits / math.sqrt(self.head_dim)
        attention = torch.softmax(logits, dim=-1)
        retrieved_heads = torch.einsum("bnhm,mhd->bnhd", attention, self.memory_values)
        retrieved = retrieved_heads.reshape(batch, nodes, self.d_model)

        gate = self.gate(torch.cat((state, base, retrieved), dim=-1))
        candidate = self.prompt_projection(torch.cat((state, retrieved), dim=-1))
        candidate = torch.tanh(self.prompt_norm(candidate)) / math.sqrt(self.d_model)
        scale = self.prompt_scale.clamp(min=0.01, max=1.0)
        delta = candidate * gate * scale

        with torch.no_grad():
            mean_usage = attention.detach().mean(dim=(0, 1, 2))
            entropy = -(attention.detach().clamp_min(1e-8) *
                        attention.detach().clamp_min(1e-8).log()).sum(dim=-1)
            usage_entropy = -(mean_usage.clamp_min(1e-8) *
                              mean_usage.clamp_min(1e-8).log()).sum()
            top1 = torch.bincount(
                attention.detach().argmax(dim=-1).reshape(-1),
                minlength=self.memory_size
            ).float()
            top1 = top1 / top1.sum().clamp_min(1.0)
            base_norm = base.detach().norm(dim=-1).mean().clamp_min(1e-8)
            delta_norm = delta.detach().norm(dim=-1).mean()
            normalized_keys = F.normalize(self.memory_keys.detach().reshape(self.memory_size, self.d_model), dim=-1)
            gram = normalized_keys @ normalized_keys.transpose(0, 1)
            off_diagonal = gram - torch.eye(
                self.memory_size, device=gram.device, dtype=gram.dtype
            )
            self.last_diagnostics = {
                "state_norm_mean": float(state.detach().norm(dim=-1).mean().cpu()),
                "dynamic_prompt_norm_mean": float(delta_norm.cpu()),
                "dynamic_to_static_norm_ratio": float((delta_norm / base_norm).cpu()),
                "gate_mean": float(gate.detach().mean().cpu()),
                "gate_std": float(gate.detach().std(unbiased=False).cpu()),
                "attention_entropy_mean": float(entropy.mean().cpu()),
                "attention_entropy_normalized": float(
                    (entropy.mean() / math.log(self.memory_size)).cpu()
                ),
                "memory_usage_entropy_normalized": float(
                    (usage_entropy / math.log(self.memory_size)).cpu()
                ),
                "memory_top1_usage": top1.cpu().tolist(),
                "memory_mean_attention": mean_usage.cpu().tolist(),
                "memory_key_offdiag_cosine_sq": float(
                    (off_diagonal.square().sum() /
                     (self.memory_size * (self.memory_size - 1))).cpu()
                ),
                "prompt_scale": float(scale.detach().cpu()),
            }
        return delta, self.last_diagnostics


class UrbanPG(nn.Module):
    def __init__(
        self,
        device,
        input_dim=3,
        d_model=64,
        num_nodes=170,
        input_len=12,
        output_len=12,
        dropout=0.1,
        model_p = None,
        mode = "pre-train"
    ):
        super().__init__()

        # attributes
        self.device = device
        self.num_nodes = num_nodes
        self.node_dim = d_model
        self.input_len = input_len
        self.input_dim = input_dim
        self.output_len = output_len
        d_model = 256
        self.p = min(max(0.1, 0), 1)
        self.alpha = 0.1
        
        self.node_emb = nn.Parameter(torch.empty(d_model, num_nodes))
        nn.init.xavier_uniform_(self.node_emb)
        self.shared_embed = nn.Parameter(torch.zeros(1, d_model))
        self.t_emb = TemporalEmbedding(d_model)
        self.dynamic_prompt = None
        self.last_dtpp_stats = {}
        # self.t_emb = model_p.TemporalEmbedding

        self.conv = model_p.conv
        self.st_module =  model_p.st_module
        self.regression_layer = model_p.regression_layer

    def enable_dynamic_prompt(self, memory_size=8, state_dim=128, memory_heads=4,
                               dropout=0.1, init_prompt_scale=0.25):
        """Attach DTPP to the target adaptation model; backbone stays frozen."""
        if self.dynamic_prompt is not None:
            raise RuntimeError("DTPP is already enabled on this model")
        self.dynamic_prompt = DynamicTrafficPrompt(
            d_model=self.node_emb.shape[0],
            state_dim=state_dim,
            memory_size=memory_size,
            memory_heads=memory_heads,
            dropout=dropout,
            init_prompt_scale=init_prompt_scale,
        ).to(device=self.node_emb.device, dtype=self.node_emb.dtype)
        return self.dynamic_prompt

    def param_num(self):
        return sum([param.nelement() for param in self.parameters()])


    def apply_rpr(self, embeddings, training=True):
        """结合共享嵌入+随机节点嵌入的SSE正则化"""
        # embeddings [num_nodes, emb_dim]
        # self.shared_embed [1, emb_dim] 共享嵌入

        if not training or self.p == 0:
            return embeddings
        
        shared_embed = self.shared_embed

        num_nodes, emb_dim = embeddings.shape
        device = embeddings.device
        
        # 生成总替换掩码 (决定哪些节点需要被替换)
        replace_mask = torch.rand(num_nodes, 1, device=device) < self.p
        
        # 生成策略选择掩码 (决定替换时使用共享嵌入还是随机节点)
        strategy_mask = torch.rand(num_nodes, 1, device=device) < self.alpha  # alpha是共享嵌入的使用比例
        
        # 随机节点嵌入 (版本1的逻辑)
        random_idx = torch.randint(0, num_nodes, (num_nodes,), device=device)
        random_emb = embeddings[random_idx]
        
        # 共享嵌入 (版本2的逻辑，假设已初始化)
        shared_emb = shared_embed.expand(num_nodes, -1)  # 扩展为[N,D]
        
        # 组合策略：选择替换方式
        replace_emb = torch.where(
            strategy_mask, 
            shared_emb,     # 使用共享嵌入
            random_emb      # 使用随机节点嵌入
        )
        # 应用最终替换
        return torch.where(replace_mask, replace_emb, embeddings)
    

    def forward(self, x, training=False):
        # node_emb = self.node_emb
        # x: [B,T,N,1] input traffic
        # te: [B,T,N,2] time information
        E_node_base = self.apply_rpr(self.node_emb.permute(1,0), training).permute(1,0)  # [D,N]
        if self.dynamic_prompt is None:
            node_emb = E_node_base.unsqueeze(0).unsqueeze(-1).expand(x.shape[0], -1, -1, 1)
            node_emb_for_attention = E_node_base
            self.last_dtpp_stats = {}
        else:
            base_nodes = E_node_base.transpose(0, 1).contiguous()  # [N,D]
            dynamic_delta, dtpp_stats = self.dynamic_prompt(x, base_nodes)  # [B,N,D]
            sample_nodes = base_nodes.unsqueeze(0) + dynamic_delta
            node_emb = sample_nodes.transpose(1, 2).unsqueeze(-1).contiguous()  # [B,D,N,1]
            node_emb_for_attention = sample_nodes.transpose(1, 2).contiguous()  # [B,D,N]
            self.last_dtpp_stats = dtpp_stats

        tem_emb = self.t_emb(x[...,1:3])
        h = self.conv(x[...,0:1])
        h = self.st_module(h, tem_emb, node_emb, node_emb_for_attention)
        y = self.regression_layer(h)
        return y # [B,T,N,1]
    