from __future__ import annotations

import logging
import math
import random

import torch
import torch.nn as nn

from utils.imcts_utils import (ExpState, GPManager, MCTSNode, PrimSet,
                               jump_crossover, jump_mutation, update_terminal_status)
from seq_deal.seq_penalty import SeqPenalty
from seq_deal.seq_scorer import SeqScorer
from seq_deal.sequence_ops import SequenceOps
from seq_deal.vocab import Vocab
from utils.utils import compute_reward, train_loss, to_expr_str
from utils.utils import PAD, EMPTY, interpret, decode

_logger = logging.getLogger("diff_imcts")


class DiffIMCTS(nn.Module):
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

        self.ps = PrimSet(self.vocab)
        self.gp = GPManager(self.ps)
        self.max_depth = self.config.max_depth
        self.max_unary = getattr(self.config, "max_unary", 10 ** 6)
        self.max_const = int(self.config.max_params) if self.vocab.const_id is not None else 0
        self.queue_size = self.config.queue_size
        self.ext_c = self.config.ext_c
        self.gamma = self.config.gamma
        self.gp_rate = self.config.gp_rate
        self.mutation_rate = self.config.mutation_rate
        self.exploration_rate = self.config.exploration_rate
        self.n_free_steps = int(self.config.max_len) if int(self.config.full_rollout) else int(self.config.d_playout)

        self.eqtree, self.best, self.consts = None, None, None
        self.root = None
        self.n_nodes = 1
        self.data = None
        self.cache = {}
        self.cache_max = 200000

    def new_state(self):
        return ExpState(self.ps, self.max_depth, self.max_unary, self.max_const, self.config.max_len)

    def init_models(self, Xt, yt):
        self.root = MCTSNode(None, -1, self.queue_size)
        self.n_nodes = 1
        self.cache = {}
        root_tok = torch.full((self.config.max_len,), PAD, dtype=torch.long, device=self.device)
        root_tok[0] = EMPTY
        self.root_tok = root_tok

        K = max(1, self.config.max_params)
        lo, hi = tuple(self.config.const_range)
        self.consts = nn.Parameter(torch.empty(K, device=self.device).uniform_(lo, hi))
        self.params = list(self.scorer.parameters()) + [self.consts]
        self.opt = torch.optim.Adam(self.params, lr=self.config.lr)

        self.ss_tot = ((yt - yt.mean()) ** 2).sum().clamp(min=1e-12)
        self.y_var = yt.var(unbiased=False).clamp(min=1e-12)
        self.data = (Xt.to(self.device), yt.to(self.device))
        self.inner = self.init_inner(Xt)

    def init_inner(self, Xt):
        lo = Xt.min(dim=1, keepdim=True).values
        hi = Xt.max(dim=1, keepdim=True).values
        mid = (hi + lo) / 2
        half = ((hi - lo) / 2).clamp(min=1e-12)
        radius = ((Xt - mid).abs() / half).amax(0)
        inner = radius <= radius.median()
        return inner if int(inner.sum()) >= 6 else torch.ones_like(inner)

    def affine(self, yhat, yt, inner=None):
        B = yhat.shape[0]
        if not self.config.affine:
            return yhat, yhat.new_ones(B), yhat.new_zeros(B)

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

        if not bool(torch.isfinite(c).all()):
            return

        with torch.no_grad():
            yh, a_, b_ = self.affine(interpret(vc, tok, Y, Xt, c), yt)
            r2, cx, reward = compute_reward(yh, yt, tok, self.ss_tot, self.config.eta)
        if float(r2[0]) >= bst["r2"]:
            bst.update(consts=c.detach().clone(), a=float(a_[0]), b=float(b_[0]), r2=float(r2[0]), reward=float(reward[0]))
            self.eqtree = to_expr_str(self.vocab, bst["tok"], bst["consts"], bst["a"], bst["b"])

    def eval_path(self, ops):
        Xt, yt = self.data
        key = tuple(ops)
        rec = self.cache.get(key)

        if rec is None:
            L = self.config.max_len
            tok = torch.full((1, L), PAD, dtype=torch.long, device=self.device)
            tok[0, :len(key)] = torch.tensor(key, dtype=torch.long, device=self.device)
            Y = self.ops.onehot(tok)
            consts = self.fit_consts(tok, Xt, yt).detach()
            with torch.no_grad():
                yhat = interpret(self.vocab, tok, Y, Xt, consts)
                yhat_s, a, b = self.affine(yhat, yt)
                r2, cx, reward = self.reward(yhat_s, yt, tok)
            r = float(reward[0])
            rec = dict(tok=tok[0].clone(), consts=consts[0].clone(), a=float(a[0]), b=float(b[0]),
                       r2=float(r2[0]), cx=int(cx[0]), reward=r if math.isfinite(r) else 0.0)

            if len(self.cache) >= self.cache_max:
                self.cache.clear()
            self.cache[key] = rec

        self.update_best(rec["tok"], rec["consts"], rec["a"], rec["b"], rec["r2"], rec["cx"], rec["reward"])

        return rec["reward"]

    def state_jump(self, node, state):
        if random.random() < self.mutation_rate:
            jump_mutation(node, state, self.gp, self.eval_path)
        else:
            jump_crossover(node, state, self.gp, self.eval_path)

    def pack(self, avail, states):
        B = len(avail)
        M = max((len(a) for a in avail), default=0)
        if M == 0:
            return None
        pad = int(self.vocab.action_ids[0])
        act = [a + [pad] * (M - len(a)) for a in avail]
        valid = [[True] * len(a) + [False] * (M - len(a)) for a in avail]
        pos = [[len(s.ops)] * M for s in states]
        dev = self.device
        return (torch.tensor(pos, dtype=torch.long, device=dev),
                torch.tensor(act, dtype=torch.long, device=dev),
                torch.tensor(valid, dtype=torch.bool, device=dev))

    def apply_move(self, tok, Y, state, move):
        pos = torch.tensor([[len(state.ops)]], dtype=torch.long, device=self.device)
        act = torch.tensor([[move]], dtype=torch.long, device=self.device)
        cand_tok, cand_Y = self.ops.apply_action(tok, Y, pos, act)
        return cand_tok[:, 0], cand_Y[:, 0]

    def ext_bias(self, children):
        vals = [0.0] + [ch.ucb(self.ext_c, self.gamma) for ch in children]
        return torch.tensor(vals, dtype=torch.float32, device=self.device).unsqueeze(0)

    def select(self):
        node = self.root
        node.visits += 1
        state = self.new_state()
        tok = self.root_tok.unsqueeze(0)
        Y = self.ops.onehot(tok)

        while not node.is_leaf():
            if random.random() < self.gp_rate:
                self.state_jump(node, state)

            children = list(node.children.values())
            if random.random() < self.exploration_rate:
                pool = [ch for ch in children if not ch.is_terminal] or children
                nxt = random.choice(pool)
                tok, Y = self.apply_move(tok, Y, state, nxt.move)
            else:
                live = [ch for ch in children if not (ch.is_terminal and ch.visits > 0)] or children
                pos, act, valid = self.pack([[ch.move for ch in live]], [state])
                stay_ok = torch.zeros(1, dtype=torch.bool, device=self.device)
                tok, Y, idx, _ = self.ops.decide(self.scorer, tok, Y, pos, act, valid, stay_ok, tau=self.config.eta, bias=self.ext_bias(live))
                nxt = live[int(idx) - 1]

            node = nxt
            node.visits += 1
            state.add_op(node.move)
        return node, tok, Y, state

    def expand(self, node, tok, Y, state):
        if state.is_terminal():
            return node, tok, Y, state, False, None
        if not node.unexpanded:
            node.unexpanded = list(state.available_ops())

        moves = list(node.unexpanded)
        pos, act, valid = self.pack([moves], [state])
        stay_ok = torch.zeros(1, dtype=torch.bool, device=self.device)
        tok, Y, idx, logp = self.ops.decide(self.scorer, tok, Y, pos, act, valid, stay_ok, tau=self.config.eta, bias=None)

        mv = moves[int(idx) - 1]
        node.unexpanded.remove(mv)
        child = node.children.get(mv)
        if child is None:
            child = MCTSNode(node, mv, self.queue_size)
            node.children[mv] = child
            self.n_nodes += 1
        child.visits += 1
        state.add_op(mv)

        return child, tok, Y, state, True, logp

    def policy_step(self, tok, Y, states, paths, leaf_only=False):
        ar = self.ps.arity
        avail = []
        for s in states:
            a = [] if s.is_terminal() else s.available_ops()
            if leaf_only:
                a = [o for o in a if ar[o] == 0]
            avail.append(a)

        packed = self.pack(avail, states)
        if packed is None:
            return tok, Y

        pos, act, valid = packed
        stay_ok = ~valid.any(1)
        tok, Y, idx, _ = self.ops.decide(self.scorer, tok, Y, pos, act, valid, stay_ok, tau=self.config.eta, bias=None)
        for b, i in enumerate(idx.tolist()):
            if i > 0:
                op = avail[b][i - 1]
                states[b].add_op(op)
                paths[b].append(op)

        return tok, Y

    def simulate(self, tok, Y, state):
        if state.is_terminal():
            return tok, Y, [[]]

        B = self.config.n_playout
        tok, Y = tok.expand(B, -1).clone(), Y.expand(B, -1, -1)
        states = [state.clone() for _ in range(B)]
        paths = [[] for _ in range(B)]

        for _ in range(self.n_free_steps):
            if all(s.is_terminal() for s in states):
                break
            tok, Y = self.policy_step(tok, Y, states, paths)

        for _ in range(self.config.max_len):
            if all(s.is_terminal() for s in states):
                break
            tok, Y = self.policy_step(tok, Y, states, paths, leaf_only=True)

        return tok, Y, paths

    @torch.no_grad()
    def predict(self, Xt):
        tok = self.best["tok"].unsqueeze(0)
        yhat = interpret(self.vocab, tok, self.ops.onehot(tok), Xt, self.best["consts"])[0]
        yhat = yhat * self.best.get("a", 1.0) + self.best.get("b", 0.0)

        return yhat.cpu().numpy()

    def sample_batch(self, Xt, yt):
        N = yt.numel()
        nb = self.config.fit_batch
        if nb <= 0 or nb >= N:
            return Xt, yt, self.inner
        idx = torch.randperm(N, device=Xt.device)[:nb]
        inner_b = self.inner[idx]

        return Xt[:, idx], yt[idx].to(Xt.dtype), inner_b if int(inner_b.sum()) >= 6 else torch.ones_like(inner_b)

    def forward(self, Xt, yt):
        Xt, yt = Xt.to(self.device), yt.to(self.device)
        self.data = (Xt, yt)

        node, tok, Y, state = self.select()
        node, tok, Y, state, created, _ = self.expand(node, tok, Y, state)
        tok, Y, paths = self.simulate(tok, Y, state)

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
            yhat_full_s, a_full, b_full = self.affine(yhat_full, yt)
            r2, cx, reward = compute_reward(yhat_full_s, yt, tok, self.ss_tot, self.config.eta)
            b = int(reward.argmax())
            best_consts = consts_b[b].detach().clone()
            self.update_best(tok[b], best_consts, float(a_full[b]), float(b_full[b]), float(r2[b]), int(cx[b]), float(reward[b]))

        loss_b = train_loss(yhat_s, yb, self.y_var)
        if self.config.use_viol_pen:
            loss_b = loss_b + self.config.viol_pen * self.seq_penal.pow_penalty(tok).to(loss_b.dtype)

        k = min(self.config.topk, loss_b.numel())
        loss = torch.topk(loss_b, k, largest=False).values.mean()
        if loss.requires_grad:
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(self.params, self.config.grad_clip)
            if math.isfinite(float(gn)):
                self.opt.step()

        if not paths[0]:
            node.is_terminal = True
        for pth, r in zip(paths, reward.tolist()):
            if math.isfinite(r):
                node.backpropagate(tuple(pth), float(r))
        update_terminal_status(node)
        if created:
            node.inherit_from_parent()

        with torch.no_grad():
            self.consts.data.lerp_(best_consts, 0.1)

        return loss.detach(), self.best["r2"] if self.best is not None else 0.0, self.eqtree
