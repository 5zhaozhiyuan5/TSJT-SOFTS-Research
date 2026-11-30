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
        # Keep the official static-node path numerically unchanged. DTPP may
        # optionally supply per-window node embeddings [B, D, N].
        if node_emb.dim() == 2:
            node_emb_k = torch.softmax(node_emb.t() / math.sqrt(self.d_model), dim=-1)
        elif node_emb.dim() == 3:
            if node_emb.shape[0] != input.shape[0] or node_emb.shape[1] != self.d_model or node_emb.shape[2] != input.shape[2]:
                raise ValueError(
                    f"Dynamic node embedding must be [B,{self.d_model},{input.shape[2]}], "
                    f"got {tuple(node_emb.shape)}"
                )
            node_emb_k = torch.softmax(node_emb.transpose(1, 2) / math.sqrt(self.d_model), dim=-1)
        else:
            raise ValueError(f"node_emb must be rank 2 or 3, got rank {node_emb.dim()}")

        kv = torch.einsum("btnx, btny->btxy", key, value)
        if node_emb.dim() == 2:
            node_emb_v = torch.einsum("nx, btny->btxy", node_emb_k, value)
        else:
            node_emb_v = torch.einsum("bnx, btny->btxy", node_emb_k, value)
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
    

class UrbanPG(nn.Module):
    def __init__(
        self,
        device,
        input_dim=3,
        d_model=64,
        input_len=12,
        output_len=12,
    ):
        super().__init__()

        # attributes
        self.device = device
        self.node_dim = d_model
        self.input_len = input_len
        self.input_dim = input_dim
        self.output_len = output_len
        self.p = min(max(0.1, 0), 1)
        self.alpha = 0.1
        d_model = 256

        if input_len==96:
            patch = 4
        elif input_len==12:
            patch = 1
        elif input_len==288:
            patch = 12

        self.node_emb1 = nn.Parameter(torch.empty(d_model, 2352))
        nn.init.xavier_uniform_(self.node_emb1)
        self.shared_embed1 = nn.Parameter(torch.zeros(1, d_model))
        
        self.node_emb2 = nn.Parameter(torch.empty(d_model, 1859))
        nn.init.xavier_uniform_(self.node_emb2)
        self.shared_embed2 = nn.Parameter(torch.zeros(1, d_model))

        self.node_emb3 = nn.Parameter(torch.empty(d_model, 1022))
        nn.init.xavier_uniform_(self.node_emb3)
        self.shared_embed3 = nn.Parameter(torch.zeros(1, d_model))

        self.node_emb4 = nn.Parameter(torch.empty(d_model, 716))
        nn.init.xavier_uniform_(self.node_emb4)
        self.shared_embed4 = nn.Parameter(torch.zeros(1, d_model))

        self.node_emb5 = nn.Parameter(torch.empty(d_model, 953))
        nn.init.xavier_uniform_(self.node_emb5)
        self.shared_embed5 = nn.Parameter(torch.zeros(1, d_model))


        self.t_emb1 = TemporalEmbedding(d_model)
        self.t_emb2 = TemporalEmbedding(d_model)
        self.t_emb3 = TemporalEmbedding(d_model)
        self.t_emb4 = TemporalEmbedding(d_model)
        self.t_emb5 = TemporalEmbedding(d_model)


        self.conv = nn.Sequential(
            nn.Conv2d(12, d_model, (1,1)),
            nn.ReLU()
        )

        self.st_module = ST_Encoder(
            d_model=d_model,
            )

        self.regression_layer = nn.Conv2d(
            d_model, self.output_len, kernel_size=(1, 1)
        )
    

    def param_num(self):
        return sum([param.nelement() for param in self.parameters()])


    def apply_rpr(self, embeddings, training=True):
        """结合共享嵌入+随机节点嵌入的SSE正则化"""
        # embeddings [num_nodes, emb_dim]
        # self.shared_embed [1, emb_dim] 共享嵌入

        if not training or self.p == 0:
            return embeddings
        
        if embeddings.shape[0] == 2352:
            shared_embed = self.shared_embed1
        elif embeddings.shape[0] == 1859:
            shared_embed = self.shared_embed2
        elif embeddings.shape[0] == 1022:
            shared_embed = self.shared_embed3
        elif embeddings.shape[0] == 716:
            shared_embed = self.shared_embed4
        elif embeddings.shape[0] == 953:
            shared_embed = self.shared_embed5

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
        # x: [B,T,N,1] input traffic
        # te: [B,T,N,2] time information
        if x.shape[2] == 2352:
            node_emb = self.node_emb1
            t_emb = self.t_emb1
        elif x.shape[2] == 1859:
            node_emb = self.node_emb2    
            t_emb = self.t_emb2
        elif x.shape[2] == 1022:
            node_emb = self.node_emb3
            t_emb = self.t_emb3
        elif x.shape[2] == 716:
            node_emb = self.node_emb4
            t_emb = self.t_emb4
        elif x.shape[2] == 953:
            node_emb = self.node_emb5
            t_emb = self.t_emb5

        E_node_base = self.apply_rpr(node_emb.permute(1,0), training).permute(1,0)  # (num_nodes, node_dim)
        node_emb = E_node_base.unsqueeze(0).unsqueeze(-1).expand(x.shape[0], -1, -1, 1)
        tem_emb = t_emb(x[...,1:3])
        h = self.conv(x[...,0:1])
        h = self.st_module(h, tem_emb, node_emb, E_node_base)
        y = self.regression_layer(h)
        return y # [B,T,N,1]
    