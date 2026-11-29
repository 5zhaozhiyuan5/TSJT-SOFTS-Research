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
    
    def forward(self, input, node_emb):
        #  input : [B, d_model, num_nodes, seq_length]
        #  node_emb : [d_model, num_nodes]
        query, key, value = self.qkv(input).chunk(3, dim=1)

        query = query.permute(0,3,2,1) 
        key = key.permute(0,3,2,1)      
        value = value.permute(0,3,2,1)

        query = torch.softmax(query / math.sqrt(self.d_model), dim=-1)
        key = torch.softmax(key / math.sqrt(self.d_model), dim=-1)
        node_emb_k = torch.softmax(node_emb.t() / math.sqrt(self.d_model), dim=-1)
        
        kv = torch.einsum("btnx, btny->btxy", key, value)
        node_emb_v = torch.einsum("nx, btny->btxy", node_emb_k, value)

        out = torch.einsum("btnx, btxy->btny", query, (kv + node_emb_v))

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
        
    def forward(self, x, node_emb, node_emb2):
        x = x + node_emb * self.attn(modulate(self.norm1(x), node_emb, 0), node_emb2)
        x = x + node_emb * self.mlp(modulate(self.norm2(x), node_emb, 0))
        return x 

    
class UrbanPG(nn.Module):
    """Some Information about EAC_Model"""
    def __init__(self, args):
        super(UrbanPG, self).__init__()
        self.args = args
        self.dropout = args.dropout
        
        channels = args.model["hidden_channel"]
        self.p = min(max(0.1, 0), 1)  # 设置为0.1，但确保在0-1范围内
        self.alpha = 0.1
        self.num_layers = 1

        self.shared_embed = nn.Parameter(torch.zeros(1, channels))

        self.conv = nn.Sequential(
            nn.Conv2d(12, channels, (1,1)),
            nn.ReLU()
        )

        self.st_module = ST_Encoder(
            d_model=channels,
            )

        self.final_layer = nn.Conv2d(
            channels, 12, kernel_size=(1, 1)
        )

        self.fc = nn.Linear(args.model["out_channel"], args.y_len)
        self.activation = nn.GELU()
        self.node_emb = nn.Parameter(torch.empty(args.base_node_size, args.model["hidden_channel"]).uniform_(-0.1, 0.1))
        self.year = args.year
        self.num_nodes = args.base_node_size
    

    def apply_rpr(self, embeddings, training=True):
        """结合共享嵌入+随机节点嵌入的SSE正则化"""
        # embeddings [num_nodes, emb_dim]
        # self.shared_embed [1, emb_dim] 共享嵌入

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

    def count_parameters(self):
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        self.args.logger.info(f"Total Parameters: {total_params}")
        self.args.logger.info(f"Trainable Parameters: {trainable_params}")
    
    def expand_adaptive_params(self, new_num_nodes):
        if new_num_nodes > self.num_nodes:
            new_params = nn.Parameter(torch.empty(new_num_nodes - self.num_nodes, self.args.model["hidden_channel"], dtype=self.node_emb.dtype, device=self.node_emb.device).uniform_(-0.1, 0.1))
            self.node_emb = nn.Parameter(torch.cat([self.node_emb, new_params], dim=0))
            self.num_nodes = new_num_nodes

    def forward(self, data, adj, training=False):
        N = adj.shape[0]
        x = data.x.reshape((-1, N, self.args.model["in_channel"]))  
        B, N, T = x.shape

        #######
        x_in = x.permute(0,2,1).unsqueeze(-1) # torch.Size([64, 12, 655, 1])

        E_node_base = self.apply_rpr(self.node_emb, training).permute(1,0)  # (num_nodes, node_dim)
        node_emb = E_node_base.unsqueeze(0).unsqueeze(-1).expand(x.shape[0], -1, -1, 1)

        h = self.conv(x_in)

        h = self.st_module(h, node_emb, E_node_base)
        x = self.final_layer(h).squeeze(-1).permute(0,2,1) 
        ############
        x = x.reshape((-1, self.args.model["out_channel"]))         
        x = x + data.x
        x = self.fc(self.activation(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return x
    