from time import sleep
from time import sleep
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops import rearrange, repeat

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


class STCA(nn.Module): 
    def __init__(self, d_model, head):
        super(STCA, self).__init__()
        assert d_model % head == 0
        self.d_k = d_model // head 
        self.head = head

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

    def forward(self, input, t_emb,  node_emb):
        _, d_model, num_nodes, seq_length = input.shape
        query, key, value = self.qkv(input).chunk(3, dim=1)
        query = query.view(
            query.shape[0], -1, self.d_k, query.shape[2], seq_length
        ).permute(0, 1, 4, 3, 2)
        key = key.view(
            key.shape[0], -1, self.d_k, key.shape[2], seq_length
        ).permute(0, 1, 4, 3, 2)
        value = value.view(
            value.shape[0], -1, self.d_k, value.shape[2], seq_length
        ).permute(0, 1, 4, 3, 2)  
        t_emb = t_emb.view(
            t_emb.shape[0], -1, self.d_k, t_emb.shape[2], seq_length
        ).permute(0, 1, 4, 3, 2)
        node_emb = node_emb.view(
            node_emb.shape[0], -1, self.d_k, node_emb.shape[2], seq_length
        ).permute(0, 1, 4, 3, 2)

        key = torch.softmax(key / math.sqrt(self.d_k), dim=-1)
        query = torch.softmax(query / math.sqrt(self.d_k), dim=-1)
        t_emb = torch.softmax(t_emb / math.sqrt(self.d_k), dim=-1)
        node_emb = torch.softmax(node_emb / math.sqrt(self.d_k), dim=-1)

        kv = torch.einsum("bhlnx, bhlny->bhlxy", key, value)
        node_emb_v = torch.einsum("bhlnx, bhlny->bhlxy", node_emb, value)
        t_emb_v = torch.einsum("bhlnx, bhlny->bhlxy", t_emb, value)

        attn_qkv = torch.einsum("bhlnx, bhlxy->bhlny", query, (kv + node_emb_v + t_emb_v))
        
        x = (
            attn_qkv.permute(0, 1, 4, 3, 2)
            .contiguous()
            .view(attn_qkv.shape[0],d_model, num_nodes, seq_length)
        )
        x = self.concat(x)
        return x


class TemporalEmbedding(nn.Module):
    def __init__(self, features, time=96, day=7):
        super(TemporalEmbedding, self).__init__()
        self.time = time
        # temporal embeddings
        self.time_day = nn.Parameter(torch.empty(time, features))
        nn.init.xavier_uniform_(self.time_day)
        self.time_week = nn.Parameter(torch.empty(day, features))
        nn.init.xavier_uniform_(self.time_week)

    def forward(self, te):
        b,t,n,_ = te.shape
        t_i_d_data = te[:, -1:, :, 0]
        time_day = self.time_day[(t_i_d_data).type(torch.LongTensor)]
        d_i_w_data = te[:, -1:, :, 1]
        time_week = self.time_week[(d_i_w_data).type(torch.LongTensor)]
        tem_emb = time_day + time_week
        tem_emb = tem_emb.permute(0, 3, 2, 1)
        return tem_emb
    

class ST_Encoder(nn.Module):
    def __init__(self, d_model, head, num_nodes, seq_length=1):
        "Take in model size and number of heads."
        super(ST_Encoder, self).__init__()
        assert d_model % head == 0
        self.d_k = d_model // head  # We assume d_v always equals d_k
        self.head = head
        self.num_nodes = num_nodes
        self.seq_length = seq_length
        self.d_model = d_model

        self.attn = STCA(
            d_model, head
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
        
    def forward(self, x, tem_emb, node_emb):
        x = x + tem_emb * self.attn(modulate(self.norm1(x), tem_emb, node_emb), tem_emb, node_emb)
        x = x + tem_emb * self.mlp(modulate(self.norm2(x), tem_emb, node_emb))
        return x 



class UrbanPG(nn.Module):
    def __init__(self, d_model, num_nodes, p, tod, dow, input_len, output_len):
        super(UrbanPG, self).__init__()
        self.num_nodes = num_nodes
        self.num_layers = 1
        self.p = min(max(p, 0), 1)
        self.alpha = 0.1
        print(f"PatchSTG: num_nodes={num_nodes}, d_model={d_model}, p={self.p}")

        self.node_emb = nn.Parameter(torch.empty(d_model, num_nodes))
        nn.init.xavier_uniform_(self.node_emb)

        self.t_emb = TemporalEmbedding(d_model, tod, dow)

        self.conv = nn.Sequential(
            nn.Conv2d(input_len, d_model, (1,1)),
            nn.ReLU()
        )
        
        self.st_module = nn.ModuleList([
            ST_Encoder(
            d_model=d_model,
            )for _ in range(self.num_layers)
        ])

        self.final_layer = nn.Conv2d(
            d_model, output_len, kernel_size=(1, 1)
        )

    def apply_rpr(self, embeddings, training=True):
        """应用Stochastic Shared Embedding正则化"""
        if not training or self.p == 0:
            return embeddings
        
        num_nodes = embeddings.size(0)
        device = embeddings.device
        
        # 创建扰动后的嵌入
        mask = torch.rand(num_nodes, 1, device=device) < self.p
        random_idx = torch.randint(0, num_nodes, (num_nodes,), device=device)
        random_emb = embeddings[random_idx]
        return torch.where(mask, random_emb, embeddings)
    
    def forward(self, x, te, training=True):
        # x: [B,T,N,1] input traffic
        # te: [B,T,N,2] time information
        E_node_base = self.apply_rpr(self.node_emb.permute(1,0), training).permute(1,0)  # (num_nodes, node_dim)
        node_emb = E_node_base.unsqueeze(0).unsqueeze(-1).expand(x.shape[0], -1, -1, 1)
        tem_emb = self.t_emb(te)
        
        h = self.conv(x[...,0:1])
        for i in range(self.num_layers):
            h = self.st_module[i](h, tem_emb, node_emb)
        pred_y = self.final_layer(h)
        
        return pred_y # [B,T,N,1]
