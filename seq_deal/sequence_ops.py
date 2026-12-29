from __future__ import annotations

import torch
import torch.nn.functional as F

from utils.utils import PAD, EMPTY


class SequenceOps:
    def __init__(self, vocab, max_len: int, max_params: int, device):
        self.vocab = vocab
        self.max_len = max_len
        self.max_params = max_params
        self.device = device

    def onehot(self, tok: torch.Tensor) -> torch.Tensor:
        return F.one_hot(tok, self.vocab.V).to(torch.float32)

    def enumerate_actions(self, tok, leaf_only=False, leftmost_only=False):
        vc = self.vocab
        B, L = tok.shape
        T = vc.action_ids.numel()

        is_empty = tok == EMPTY
        if leftmost_only:
            is_empty = is_empty & (is_empty.long().cumsum(1) == 1)

        length = (tok != PAD).sum(1)
        ar = vc.arity[vc.action_ids]
        ok = is_empty.unsqueeze(-1) & ((length[:, None, None] + ar[None, None, :]) <= self.max_len)
        if leaf_only:
            ok = ok & (ar == 0)[None, None, :]

        if vc.const_id is not None:
            n_const = (tok == vc.const_id).sum(1)
            is_c = vc.action_ids == vc.const_id
            ok = ok & ~(is_c[None, None, :] & (n_const >= self.max_params)[:, None, None])

        flat = ok.reshape(B, L * T)
        M = int(flat.sum(1).max())
        if M == 0:
            return None

        key = (~flat).long() * (L * T) + torch.arange(L * T, device=tok.device).unsqueeze(0)
        order = torch.argsort(key, dim=1)[:, :M]
        valid = flat.gather(1, order)
        pos = torch.div(order, T, rounding_mode="floor")
        act = vc.action_ids[order % T]
        return pos, act, valid

    def apply_action(self, tok: torch.Tensor, Y: torch.Tensor,
                     pos: torch.Tensor, act: torch.Tensor):
        B, L = tok.shape
        j = torch.arange(L, device=tok.device).view(1, 1, L)
        p, k = pos.unsqueeze(-1), self.vocab.arity[act].unsqueeze(-1)
        is_new = (j >= p) & (j <= p + k)

        src = torch.where(j < p, j, j - k)
        src = torch.where(is_new, torch.full_like(src, L), src)
        A = F.one_hot(src, L + 1)[..., :L].to(Y.dtype)
        shifted = torch.matmul(A, Y.unsqueeze(1))
        new_tok = torch.where(j == p, act.unsqueeze(-1), torch.full_like(src, EMPTY))

        R = self.onehot(new_tok) * is_new.unsqueeze(-1).to(Y.dtype)
        tok_ext = F.pad(tok, (0, 1), value=PAD)
        gathered = tok_ext.unsqueeze(1).expand(-1, pos.shape[1], -1).gather(2, src)
        cand_tok = torch.where(is_new, new_tok, gathered)

        return cand_tok, shifted + R

    def score_candidates(self, scorer, tok, Y, cand_tok, cand_Y):
        B, M1, L, V = cand_Y.shape
        zp = scorer.encode(Y, tok == PAD)
        zc = scorer.encode(cand_Y.reshape(B * M1, L, V), (cand_tok == PAD).reshape(B * M1, L))
        return scorer.score(zp, zc.view(B, M1, -1))

    def max_min_norm(self, data, mask=None, eps=1e-8):
        if mask is None:
            lo = data.min(dim=1, keepdim=True).values
            hi = data.max(dim=1, keepdim=True).values
            return (data - lo) / (hi - lo + eps)

        big = 1e30
        lo = data.masked_fill(~mask, big).min(dim=1, keepdim=True).values
        hi = data.masked_fill(~mask, -big).max(dim=1, keepdim=True).values
        out = (data - lo) / (hi - lo + eps)

        return out.masked_fill(~mask, 0.0)

    def gumbel_ste(self, scores: torch.Tensor, mask, tau):
        raw = scores
        scores = scores.masked_fill(~mask, -1e9)

        u = torch.rand_like(raw).clamp(1e-10, 1.0 - 1e-10)
        g = -torch.log(-torch.log(u))
        z = self.max_min_norm(raw / tau, mask) + self.max_min_norm(g, mask) / 2
        z = z.masked_fill(~mask, -1e9)

        idx = z.argmax(-1)

        p = torch.softmax(z / tau, dim=-1)
        hard = F.one_hot(idx, scores.shape[-1]).to(p.dtype)

        pi = torch.softmax(scores, dim=-1)
        logp = torch.log(pi.gather(-1, idx.unsqueeze(-1)).squeeze(-1).clamp(min=1e-12))

        return hard + (p - p.detach()), idx, logp

    def decide(self, scorer, tok, Y, pos, act, valid, stay_ok, tau, bias=None):
        B = tok.shape[0]
        cand_tok, cand_Y = self.apply_action(tok, Y, pos, act)
        cand_tok = torch.cat([tok.unsqueeze(1), cand_tok], dim=1)
        cand_Y = torch.cat([Y.unsqueeze(1), cand_Y], dim=1)
        mask = torch.cat([stay_ok.unsqueeze(1), valid], dim=1)
        scores = self.score_candidates(scorer, tok, Y, cand_tok, cand_Y)
        if bias is not None:
            scores = self.max_min_norm(scores, mask) + self.max_min_norm(bias, mask)

        y, idx, logp = self.gumbel_ste(scores, mask, tau)
        new_Y = torch.einsum("bm,bmlv->blv", y, cand_Y)
        new_tok = cand_tok[torch.arange(B, device=tok.device), idx]

        return new_tok, new_Y, idx, logp


