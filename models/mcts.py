# -*- coding: utf-8 -*-
from __future__ import annotations

import logging
import math
import random
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn

from utils.utils import compute_reward, PAD, EMPTY, prepare_X, interpret, decode, name_of
from seq_deal.sequence_ops import SequenceOps
from seq_deal.vocab import Vocab

class Node:

    def __init__(self, tok, parent=None):
        self.tok = tok
        self.parent = parent
        self.children: List["Node"] = []
        self.N = 0
        self.Q = 0.0
        self.reward: Optional[float] = None
        self.r2: Optional[float] = None
        self.complexity: Optional[int] = None
        self.fitted_tok: Optional[torch.Tensor] = None
        self.fitted_consts: Optional[torch.Tensor] = None

    def mean_q(self) -> float:
        return self.Q / self.N if self.N > 0 else 0.0

    def UCT(self, c: float) -> float:
        if self.parent is None:
            return float("inf")
        exploration = math.sqrt(math.log(self.parent.N + 1.0) / (self.N + 1.0))
        return self.mean_q() + c * exploration


class MCTS(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.config = args
        self.device = torch.device(self.config.device)

        self.variables = [name_of(v) for v in self.config.variables]
        self.binary = list(self.config.binary)
        self.unary = list(self.config.unary)

        self.vocab = Vocab(self.variables, self.binary, self.unary, self.config.max_params > 0, self.device)
        self.ops = SequenceOps(self.vocab, self.config.max_len, self.config.max_params, self.device)

        _dt = getattr(self.config, "dtype", "float32")
        self.dtype = getattr(torch, _dt) if isinstance(_dt, str) else _dt
        self.n_nodes = 1
        self.eqtree, self.best, self.consts, self.root = None, None, None, None
        self.ss_tot, self.y_var, self.inner = None, None, None

        self._init_tree()

    def __repr__(self):
        return f"{self.__class__.__name__}({self.eqtree})"

    def _init_tree(self):
        root_tok = torch.full((self.config.max_len,), PAD, dtype=torch.long, device=self.device)
        root_tok[0] = EMPTY
        self.root = Node(root_tok)

    def _reset(self):
        rs = getattr(self.config, "random_state", None)
        if rs is not None:
            random.seed(rs)
            np.random.seed(rs)
            torch.manual_seed(rs)

        K = max(1, self.config.max_params)
        lo, hi = self.config.const_range
        self.consts = torch.empty(K, device=self.device, dtype=self.dtype).uniform_(lo, hi)
        self.best = None
        self.eqtree = None

    def _inner(self, Xt):
        lo = Xt.min(dim=1, keepdim=True).values
        hi = Xt.max(dim=1, keepdim=True).values
        mid = (hi + lo) / 2
        half = ((hi - lo) / 2).clamp(min=1e-12)
        radius = ((Xt - mid).abs() / half).amax(0)
        inner = radius <= radius.median()
        if int(inner.sum()) < 6:
            inner = torch.ones_like(inner)
        return inner

    def init_models(self, Xt, yt):
        self._reset()
        self._init_tree()
        self.ss_tot = ((yt - yt.mean()) ** 2).sum().clamp(min=1e-12)
        self.y_var = yt.var(unbiased=False).clamp(min=1e-12)
        self.inner = self._inner(Xt)

    def setup(self, X, y):
        self._reset()
        self._init_tree()
        Xt = prepare_X(X, self.variables).to(self.device)
        yt = torch.as_tensor(np.asarray(y, dtype=np.float64).reshape(-1), device=self.device, dtype=self.dtype)
        assert Xt.shape[1] == yt.numel()
        self.ss_tot = ((yt - yt.mean()) ** 2).sum().clamp(min=1e-12)
        self.y_var = yt.var(unbiased=False).clamp(min=1e-12)
        self.inner = self._inner(Xt)
        return Xt, yt

    def _apply_action(self, tok, pos, act):
        L = tok.shape[0]
        k = int(self.vocab.arity[act].item())
        left, right = tok[:pos], tok[pos + 1:]
        return torch.cat([
            left,
            torch.tensor([act], device=self.device, dtype=torch.long),
            torch.full((k,), EMPTY, device=self.device, dtype=torch.long),
            right,
        ])[:L]

    def action(self, state, action):
        pos, act = action
        return Node(self._apply_action(state.tok, pos, act), parent=state)

    def _iter_valid_actions(self, node):
        en = self.ops.enumerate_actions(node.tok.unsqueeze(0),
                                        leftmost_only=getattr(self.config, "leftmost_only", False))
        if en is None:
            return []
        pos, act, valid = en
        return [(int(pos[0, idx]), int(act[0, idx]))
                for idx in valid[0].nonzero().flatten().tolist()]

    def pick_valid_action(self, node):
        actions = self._iter_valid_actions(node)
        return random.choice(actions) if actions else None

    def fill_to_complete(self, state):
        tok = state.tok.clone()
        for _ in range(self.config.max_len + 5):
            empties = (tok == EMPTY).nonzero().flatten()
            if len(empties) == 0:
                break
            pos = int(empties[0].item())
            tok = self._apply_action(tok, pos, random.choice(self.vocab.var_ids))
        return Node(tok)

    def _fit_consts(self, tok, Xt, yt, max_iter=100):
        K = max(1, self.config.max_params)
        if self.vocab.const_id is None or not bool((tok == self.vocab.const_id).any()):
            return torch.zeros(K, device=self.device, dtype=self.dtype)

        Y = self.ops.onehot(tok)
        c = self.consts.detach().clone().requires_grad_(True)
        opt = torch.optim.LBFGS([c], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            yhat = interpret(self.vocab, tok, Y, Xt, c)
            loss = ((yhat - yt) ** 2).mean() / self.y_var
            loss.backward()
            return loss

        try:
            opt.step(closure)
        except Exception as e:
            return self.consts.detach().clone()
        if not bool(torch.isfinite(c).all()):
            return self.consts.detach().clone()

        return c.detach()

    def refine_constants(self, Xt, yt, max_iter=100):
        if self.best is None:
            return

        b = self.best
        tok = b["tok"].unsqueeze(0)
        if self.vocab.const_id is None or not bool((tok == self.vocab.const_id).any()):
            return

        c = self._fit_consts(tok, Xt, yt, max_iter=max_iter)
        with torch.no_grad():
            yhat = interpret(self.vocab, tok, self.ops.onehot(tok), Xt, c)
            r2, cx, reward = compute_reward(yhat, yt, tok, self.ss_tot, self.config.eta)

        if float(r2[0]) >= b["r2"]:
            b.update(consts=c, r2=float(r2[0]), reward=float(reward[0]))
            self.eqtree = decode(self.vocab, b["tok"], b["consts"])

    def set_reward(self, node, Xt, yt):
        if bool((node.tok == EMPTY).any()):
            node.r2 = -float("inf")
            node.reward = -float("inf")
            node.complexity = 10**9
            return

        tok = node.tok.unsqueeze(0)
        consts = self._fit_consts(tok, Xt, yt)
        with torch.no_grad():
            yhat = interpret(self.vocab, tok, self.ops.onehot(tok), Xt, consts)
            r2, cx, reward = compute_reward(yhat, yt, tok, self.ss_tot, self.config.eta)

        node.r2 = float(r2[0])
        node.complexity = int(cx[0])
        node.reward = float(reward[0])
        node.fitted_tok = node.tok.clone()
        node.fitted_consts = consts.clone()
        if not np.isfinite(node.reward):
            node.reward = 0.0

    def select(self, root):
        node = root
        while node.children:
            node = max(node.children, key=lambda x: x.UCT(self.config.c))
        return node

    def expand(self, node):
        actions = self._iter_valid_actions(node)
        if not actions:
            return node
        node.children = [self.action(node, a) for a in actions]
        return random.choice(node.children)

    def simulate(self, node, Xt, yt):
        if node.reward is not None:
            return node.reward, node

        best = None
        for _ in range(self.config.n_playout):
            state = node
            for _ in range(self.config.d_playout):
                if not bool((state.tok == EMPTY).any()):
                    break
                a = self.pick_valid_action(state)
                if a is None:
                    break
                state = self.action(state, a)
            else:
                state = self.fill_to_complete(state)

            self.set_reward(state, Xt, yt)
            if best is None or state.reward > best.reward:
                best = state

        if best is None:
            best = node
            self.set_reward(best, Xt, yt)

        return best.reward, best

    @staticmethod
    def backpropagate(node, reward):
        while node is not None:
            node.N += 1
            node.Q += reward
            node = node.parent

    def sample_batch(self, Xt, yt):
        N = yt.numel()
        nb = self.config.fit_batch
        if nb <= 0 or nb >= N:
            return Xt, yt.to(Xt.dtype)
        idx = torch.randperm(N, device=Xt.device)[:nb]

        return Xt[:, idx], yt[idx].to(Xt.dtype)

    def predict(self, Xt):
        tok = self.best["tok"].unsqueeze(0)
        with torch.no_grad():
            yhat = interpret(self.vocab, tok, self.ops.onehot(tok), Xt, self.best["consts"])
        return yhat[0].cpu().numpy()

    def forward(self, Xt, yt):
        Xt, yt = Xt.to(self.device), yt.to(self.device)
        if self.config.use_sample_batch:
            Xb, yb = self.sample_batch(Xt, yt)
        else:
            Xb, yb = Xt, yt

        leaf = self.select(self.root)
        expanded = self.expand(leaf)
        reward_b, best_simulated = self.simulate(expanded, Xb, yb)

        r_back = reward_b
        if best_simulated is not None and best_simulated.fitted_tok is not None and np.isfinite(best_simulated.reward):
            with torch.no_grad():
                tok = best_simulated.fitted_tok.unsqueeze(0)
                yhat = interpret(self.vocab, tok, self.ops.onehot(tok), Xt, best_simulated.fitted_consts)
                r2_full, cx_full, reward_full = compute_reward(yhat, yt, tok, self.ss_tot, self.config.eta)
            r_full = float(reward_full[0])
            if np.isfinite(r_full):
                r_back = r_full
                if self.best is None or r_full > self.best["reward"]:
                    self.best = dict(tok=best_simulated.fitted_tok.detach().clone(), consts=best_simulated.fitted_consts.detach().clone(),
                                     r2=float(r2_full[0]), complexity=int(cx_full[0]), reward=r_full)
                    self.eqtree = decode(self.vocab, self.best["tok"], self.best["consts"])

        self.backpropagate(expanded, r_back)

        best_r2 = float(self.best["r2"]) if self.best is not None else 0.0

        return 0.0, best_r2, self.eqtree
