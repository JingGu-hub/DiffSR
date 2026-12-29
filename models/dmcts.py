from __future__ import annotations
import math
from typing import Optional, Tuple, Dict

import torch
import torch.nn as nn

from seq_deal.seq_penalty import SeqPenalty
from utils.utils import compute_reward, to_expr_str, train_loss
from seq_deal.seq_scorer import SeqScorer
from seq_deal.sequence_ops import SequenceOps
from utils.utils import PAD, EMPTY, interpret, decode
from seq_deal.vocab import Vocab

class Node:
    def __init__(self, tok, parent=None, action=None):
        self.tok = tok
        self.parent = parent
        self.action = action
        self.children: Dict[Tuple[int, int], Node] = {}
        self.N = 0
        self.Q = 0.0
        self.complete = not bool((tok == EMPTY).any())
        self.n_legal: Optional[int] = None
        self.dead = False

    def mean_q(self) -> float:
        return self.Q / self.N if self.N > 0 else 0.0

class DiffMCTS(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.config = args
        self.device = torch.device(self.config.device)

        self.variables = self.config.variables
        self.binary = list(self.config.binary)
        self.unary = list(self.config.unary)

        self.vocab = Vocab(self.variables, self.binary, self.unary, self.config.max_params > 0, self.device)
        self.ops = SequenceOps(self.vocab, self.config.max_len, self.config.max_params, self.device)
        self.seq_penal = SeqPenalty(vocab=self.vocab)
        self.scorer = SeqScorer(self.vocab.V, self.config.max_len, self.config.d_model, self.config.n_layers, self.config.n_heads).to(self.device)

        self.eqtree, self.best, self.consts = None, None, None

    def init_models(self, Xt, yt):
        root_tok = torch.full((self.config.max_len,), PAD, dtype=torch.long, device=self.device)
        root_tok[0] = EMPTY
        self.root = Node(root_tok)
        self.n_nodes = 1

        K = max(1, self.config.max_params)
        c_lo, c_hi = tuple(self.config.const_range)  # 改名：参数界
        self.consts = nn.Parameter(torch.empty(K, device=self.device).uniform_(c_lo, c_hi))
        self.params = list(self.scorer.parameters()) + [self.consts]
        self.opt = torch.optim.Adam(self.params, lr=self.config.lr)

        y_centered = yt - yt.mean()
        self.ss_tot = (y_centered ** 2).sum().clamp(min=1e-12)
        n = yt.numel()
        self.y_var = (self.ss_tot / n).clamp(min=1e-12)

        x_lo = Xt.min(dim=1, keepdim=True).values
        x_hi = Xt.max(dim=1, keepdim=True).values
        mid = (x_hi + x_lo) / 2
        half = ((x_hi - x_lo) / 2).clamp(min=1e-12)
        radius = ((Xt - mid).abs() / half).amax(0)
        inner = radius <= radius.median()
        if int(inner.sum()) < 6:
            inner = torch.ones_like(inner)

        self.inner = inner

    def affine(self, yhat, yt, inner=None):
        yh = torch.nan_to_num(yhat.double(), nan=0.0, posinf=1e12, neginf=-1e12)
        y = yt.double()

        m = self.inner if inner is None else inner

        yi, hi = y[m], yh[:, m]
        mh = hi.mean(1, keepdim=True)
        my = yi.mean()
        dh = hi - mh
        cov = (dh * (yi - my)).mean(1, keepdim=True)
        var = (dh * dh).mean(1, keepdim=True)
        a = cov / (var + 1e-10)
        b = my - a * mh
        ys = (a * yh + b).to(yhat.dtype)

        return ys, a.squeeze(1).to(yhat.dtype), b.squeeze(1).to(yhat.dtype)

    def update_best(self, tok, consts, a, b, r2, cx, reward):
        rec = dict(tok=tok.detach().clone(), consts=consts.detach().clone(), a=float(a), b=float(b), r2=float(r2),
                   complexity=int(cx), reward=float(reward))
        if self.best is None or reward > self.best["reward"]:
            self.best = rec
            self.eqtree = to_expr_str(self.vocab, tok, consts, a, b)

    def get_n_legal(self, node):
        if node.n_legal is None:
            en = self.ops.enumerate_actions(node.tok.unsqueeze(0), leftmost_only=self.config.leftmost_only)
            node.n_legal = 0 if en is None else int(en[2].sum())
        return node.n_legal

    def uct_bias(self, node: Node, children):
        if children is None:
            children = list(node.children.values())

        logn = math.log(node.N + 1.0)
        vals = [self.config.c * math.sqrt(logn)]
        for ch in children:
            vals.append(ch.mean_q() + self.config.c * math.sqrt(logn / (ch.N + 1.0)))
        return self.config.uct_weight * torch.tensor(vals, dtype=torch.float32, device=self.device).unsqueeze(0)

    def fit_consts(self, tok, Xt, yt, inner=None):
        B, vc = tok.shape[0], self.vocab

        if vc.const_id is None or self.config.const_fit_steps <= 0 or not bool((tok == vc.const_id).any()):
            return self.consts.unsqueeze(0).expand(B, -1)

        c = self.consts.detach().unsqueeze(0).repeat(B, 1).requires_grad_(True)
        opt = torch.optim.Adam([c], lr=0.1)
        Y = self.ops.onehot(tok)
        for _ in range(self.config.const_fit_steps):
            opt.zero_grad()
            yh = interpret(vc, tok, Y, Xt, c)
            yh, _, _ = self.affine(yh, yt, inner)
            err = torch.nan_to_num((yh - yt) ** 2 / self.y_var, nan=1e4, posinf=1e4, neginf=1e4).clamp(max=1e4)
            torch.log1p(err.mean(1)).sum().backward()
            opt.step()

        return torch.nan_to_num(c.detach())

    def refine_constants(self, Xt, yt, max_iter=100):
        bst, vc = self.best, self.vocab
        if bst is None or vc.const_id is None or not bool((bst["tok"] == vc.const_id).any()):
            return

        tok = bst["tok"].unsqueeze(0)
        Y = self.ops.onehot(tok)
        c = bst["consts"].clone().requires_grad_(True)
        opt = torch.optim.LBFGS([c], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            yh, _, _ = self.affine(interpret(vc, tok, Y, Xt, c), yt)
            loss = ((yh[0] - yt) ** 2).mean() / self.y_var
            loss.backward()
            return loss
        opt.step(closure)

        with torch.no_grad():
            yh, a_, b_ = self.affine(interpret(vc, tok, Y, Xt, c), yt)
            r2, cx, reward = compute_reward(yh, yt, tok, self.ss_tot, self.config.eta)

        if float(r2[0]) >= bst["r2"]:
            bst.update(consts=c.detach().clone(), a=float(a_[0]), b=float(b_[0]), r2=float(r2[0]), reward=float(reward[0]))
            self.eqtree = to_expr_str(self.vocab, bst["tok"], bst["consts"], bst["a"], bst["b"])

    def policy_step(self, tok, Y, leaf_only=False, leftmost_only=False):
        en = self.ops.enumerate_actions(tok, leaf_only, leftmost_only or self.config.leftmost_only)
        if en is None:
            return tok, Y
        pos, act, valid = en
        stay_ok = ~valid.any(1)
        tok, Y, _, _ = self.ops.decide(self.scorer, tok, Y, pos, act, valid, stay_ok, tau=self.config.eta, bias=None)
        return tok, Y

    def sample_batch(self, Xt, yt):
        N = yt.numel()
        nb = self.config.fit_batch

        if nb <= 0 or nb >= N:
            return Xt, yt, self.inner

        idx = torch.randperm(N, device=Xt.device)[:nb]
        inner = self.inner[idx]
        if int(inner.sum()) < 6:
            inner = torch.ones_like(inner)

        return Xt[:, idx], yt[idx].to(Xt.dtype), inner

    def select(self):
        while True:
            node = self.root
            tok = node.tok.unsqueeze(0)
            Y = self.ops.onehot(tok)
            restart = False
            while node.children:
                live = [ch for ch in node.children.values() if not ch.dead]
                can_expand = len(node.children) < self.get_n_legal(node)
                if not live:
                    if can_expand:
                        break
                    if node.parent is None:
                        for ch in node.children.values():
                            ch.dead = False
                        continue
                    node.dead = True
                    restart = True
                    break

                pos = torch.tensor([[ch.action[0] for ch in live]], device=self.device)
                act = torch.tensor([[ch.action[1] for ch in live]], device=self.device)
                valid = torch.ones_like(pos, dtype=torch.bool)
                stay_ok = torch.tensor([can_expand], device=self.device)
                tok, Y, idx, _ = self.ops.decide(self.scorer, tok, Y, pos, act, valid, stay_ok, tau=self.config.eta, bias=self.uct_bias(node, live))

                i = int(idx)
                if i == 0:
                    break
                node = live[i - 1]
            if not restart:
                return node, tok, Y

    def expand(self, node: Node, tok, Y):
        if node.complete:
            return node, tok, Y, None

        pos, act, valid = self.ops.enumerate_actions(tok, leftmost_only=self.config.leftmost_only)
        exist = torch.tensor([[(int(pos[0, m]), int(act[0, m])) in node.children
                               for m in range(pos.shape[1])]], device=self.device)

        if bool((valid & ~exist).any()):
            valid = valid & ~exist

        stay_ok = torch.zeros(1, dtype=torch.bool, device=self.device)
        new_tok, new_Y, idx, logp = self.ops.decide(self.scorer, tok, Y, pos, act, valid, stay_ok, tau=self.config.eta)

        m = int(idx) - 1
        key = (int(pos[0, m]), int(act[0, m]))
        child = node.children.get(key)
        if child is None:
            child = Node(new_tok[0].detach().clone(), parent=node, action=key)
            node.children[key] = child
            self.n_nodes += 1

        return child, new_tok, new_Y, logp

    def simulate(self, tok, Y):
        B = self.config.n_playout if bool((tok == EMPTY).any()) else 1

        tok, Y = tok.expand(B, -1).clone(), Y.expand(B, -1, -1)
        for _ in range(self.config.d_playout):
            if not bool((tok == EMPTY).any()):
                break
            tok, Y = self.policy_step(tok, Y)
        for _ in range(self.config.max_len):
            if not bool((tok == EMPTY).any()):
                break
            tok, Y = self.policy_step(tok, Y, leaf_only=True, leftmost_only=True)
        return tok, Y

    def backpropagate(self, node, reward):
        while node is not None:
            node.N += 1
            node.Q += reward
            node = node.parent

    def predict(self, Xt):
        rec = self.best

        tok = rec["tok"].unsqueeze(0)
        yhat = interpret(self.vocab, tok, self.ops.onehot(tok), Xt, rec["consts"])[0]
        yhat = yhat * rec.get("a", 1.0) + rec.get("b", 0.0)

        return yhat.cpu().numpy()

    def forward(self, Xt, yt):
        Xt, yt = Xt.to(self.device), yt.to(self.device)

        node, tok, Y = self.select()
        node, tok, Y, logp_ext = self.expand(node, tok, Y)
        tok, Y = self.simulate(tok, Y)

        if self.config.use_sample_batch:
            Xb, yb, inner_b = self.sample_batch(Xt, yt)
        else:
            Xb, yb, inner_b = Xt, yt, self.inner

        consts_b = self.fit_consts(tok, Xb, yb, inner=inner_b)
        yhat = interpret(self.vocab, tok, Y, Xb, consts_b)
        yhat_s, _, _ = self.affine(yhat, yb, inner=inner_b)

        with torch.no_grad():
            Y_hard = self.ops.onehot(tok)
            yhat_full = interpret(self.vocab, tok, Y_hard, Xt, consts_b)
            yhat_full_s, a_full, b_full = self.affine(yhat_full, yt)  # inner=None → self.inner
            r2, cx, reward = compute_reward(yhat, yt, tok, self.ss_tot, self.config.eta)
            b = int(reward.argmax())
            best_consts = consts_b[b].detach().clone()

            self.update_best(tok[b], best_consts, float(a_full[b]), float(b_full[b]), float(r2[b]), int(cx[b]), float(reward[b]))

            if node.complete:
                node.dead = True

        loss_b = train_loss(yhat_s, yb, self.y_var)
        if self.config.use_viol_pen:
            loss_b = loss_b + self.config.viol_pen * self.seq_penal.pow_penalty(tok).to(loss_b.dtype)

        k = min(self.config.topk, loss_b.numel())
        loss = torch.topk(loss_b, k, largest=False).values.mean()

        if loss.requires_grad:
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(self.params, self.config.grad_clip)
            gnorm = float(gn)
            if math.isfinite(gnorm):
                self.opt.step()

        r_final = float(reward[b])
        self.backpropagate(node, r_final)
        with torch.no_grad():
            self.consts.data.lerp_(best_consts, 0.1)

        return loss.detach(), self.best["r2"], self.eqtree


