import torch
import torch.nn as nn

class _Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, h, pad):
        x = self.n1(h)
        a, _ = self.attn(x, x, x, key_padding_mask=pad, need_weights=False)
        h = h + a
        return h + self.mlp(self.n2(h))

class SeqScorer(nn.Module):
    def __init__(self, V: int, L: int, d_model: int = 32, n_layers: int = 1, n_heads: int = 4):
        super().__init__()
        self.embed = nn.Linear(V, d_model, bias=False)          # 嵌入表 E：Y @ E
        self.pos = nn.Parameter(torch.randn(L, d_model) * 0.02)
        self.blocks = nn.ModuleList([_Block(d_model, n_heads) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))
        nn.init.normal_(self.head[-1].weight, std=0.02)
        nn.init.zeros_(self.head[-1].bias)

    def encode(self, Y: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        h = self.embed(Y) + self.pos
        for blk in self.blocks:
            h = blk(h, pad)
        h = self.norm(h)
        w = (~pad).unsqueeze(-1).to(h.dtype)
        return (h * w).sum(1) / w.sum(1).clamp(min=1.0)

    def score(self, zp: torch.Tensor, zc: torch.Tensor) -> torch.Tensor:
        zp = zp.unsqueeze(1).expand_as(zc)

        return self.head(torch.cat([zp, zc, zc - zp], dim=-1)).squeeze(-1)


