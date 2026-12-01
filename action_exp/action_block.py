"""Conditioned residual self-attention block for action flow heads."""
import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True, dropout=0)
        self.ff = nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
        self.mod = nn.Linear(d,4*d)
        self.row_only = False
        self.register_buffer("attention_bias", None, persistent=False)

    def forward(self, h, cond, *, row_only=False):
        s,b,f,g = self.mod(cond).unsqueeze(1).chunk(4,dim=-1)
        u = self.norm(h)*(1+s)+b
        mask = self.attention_bias
        if self.row_only or row_only:
            mask = ~torch.eye(u.shape[1], dtype=torch.bool, device=u.device)
        h = h+self.attn(u,u,u,need_weights=False,attn_mask=mask)[0]
        return h+self.ff(self.norm(h)*(1+f)+g)
