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


class STCA(nn.Module): 
    def __init__(self, d_model):
        super(STCA, self).__init__()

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

        self.attn = STCA(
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

        self.shared_embed = nn.Parameter(torch.zeros(1, d_model))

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

    def param_num(self):
            return sum([param.nelement() for param in self.parameters()])

    
    def apply_rpr(self, embeddings, training=True):
        """结合共享嵌入+随机节点嵌入的SSE正则化"""

        if not training or self.p == 0:
            return embeddings
        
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
        shared_emb = self.shared_embed.expand(num_nodes, -1)  # 扩展为[N,D]
        
        # 组合策略：选择替换方式
        replace_emb = torch.where(
            strategy_mask, 
            shared_emb,     # 使用共享嵌入
            random_emb      # 使用随机节点嵌入
        )
        # 应用最终替换
        return torch.where(replace_mask, replace_emb, embeddings)


    def forward(self, x, te, training=True):
        # x: [B,T,N,1] input traffic
        # te: [B,T,N,2] time information
        E_node_base = self.apply_rpr(self.node_emb.permute(1,0), training).permute(1,0)  # (num_nodes, node_dim)
        node_emb = E_node_base.unsqueeze(0).unsqueeze(-1).expand(x.shape[0], -1, -1, 1)
        tem_emb = self.t_emb(te)
        h = self.conv(x[...,0:1])
        for i in range(self.num_layers):
            h = self.st_module[i](h, tem_emb, node_emb, E_node_base)
        pred_y = self.final_layer(h)
        return pred_y # [B,T,N,1]
    
