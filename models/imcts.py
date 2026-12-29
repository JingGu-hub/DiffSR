# -*- coding: utf-8 -*-
from __future__ import annotations

import logging
import math
import random

import numpy as np
import torch
import torch.nn as nn

from utils.imcts_utils import ExpState, GPManager, PrimSet, TreeSearch
from seq_deal.sequence_ops import SequenceOps
from seq_deal.vocab import Vocab
from utils.utils import compute_reward, PAD, interpret, decode, name_of


class IMCTS(nn.Module):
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
        self.n_free = None if int(self.config.full_rollout) else int(self.config.d_playout)
        self.n_search = int(self.config.n_search) or int(self.config.n_playout)
        self.bfgs_iter = self.config.bfgs_iter

        self.n_nodes = 1
        self.n_eval = 0
        self.eqtree, self.best, self.consts = None, None, None
        self.tree = None
        self.ss_tot, self.y_var = None, None
        self.data = None
        self.fit_data = None
        self.cache = {}
        self.cache_max = 200000
        self.iter_best = None

        self.init_tree()

    def __repr__(self):
        return f"{self.__class__.__name__}({self.eqtree})"

    def new_state(self):
        return ExpState(self.ps, self.max_depth, self.max_unary, self.max_const, self.config.max_len)

    def init_tree(self):
        self.tree = TreeSearch(
            self.ps, self.gp, self.evaluate_ops, self.new_state,
            K=self.queue_size, c=self.ext_c, gamma=self.gamma,
            gp_rate=self.gp_rate, mutation_rate=self.mutation_rate,
            exploration_rate=self.exploration_rate, n_free=self.n_free)
        self.n_nodes = 1
        self.n_eval = 0
        self.cache = {}
        self.iter_best = None

    def reset(self):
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

    def init_models(self, Xt, yt):
        self.reset()
        self.init_tree()
        self.ss_tot = ((yt - yt.mean()) ** 2).sum().clamp(min=1e-12)
        self.y_var = yt.var(unbiased=False).clamp(min=1e-12)
        self.data = (Xt.to(self.device), yt.to(self.device))
        self.inner = self.init_inner(Xt)
        self.fit_data = self.data

    def init_inner(self, Xt):
        lo = Xt.min(dim=1, keepdim=True).values
        hi = Xt.max(dim=1, keepdim=True).values
        mid = (hi + lo) / 2
        half = ((hi - lo) / 2).clamp(min=1e-12)
        radius = ((Xt - mid).abs() / half).amax(0)
        inner = radius <= radius.median()

        return inner if int(inner.sum()) >= 6 else torch.ones_like(inner)

    def fit_consts(self, tok, Xt, yt, max_iter=100):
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
            with torch.enable_grad():
                opt.step(closure)
        except Exception as e:
            return self.consts.detach().clone()
        if not bool(torch.isfinite(c).all()):
            return self.consts.detach().clone()

        return c.detach()

    def sample_batch(self, Xt, yt):
        N = yt.numel()
        nb = self.config.fit_batch
        inner = self.inner

        if inner is None:
            inner = torch.ones(N, dtype=torch.bool, device=Xt.device)
        if nb <= 0 or nb >= N:
            return Xt, yt.to(Xt.dtype), inner

        idx = torch.randperm(N, device=Xt.device)[:nb]
        inner_b = inner[idx]

        return Xt[:, idx], yt[idx].to(Xt.dtype), inner_b if int(inner_b.sum()) >= 6 else torch.ones_like(inner_b)

    def eval_new(self, ops):
        Xfit, yfit = self.fit_data if self.fit_data is not None else self.data
        Xt, yt = self.data

        L = self.config.max_len
        tok = torch.full((1, L), PAD, dtype=torch.long, device=self.device)
        tok[0, :len(ops)] = torch.tensor(ops, dtype=torch.long, device=self.device)

        consts = self.fit_consts(tok, Xfit, yfit, max_iter=self.bfgs_iter)

        Y = self.ops.onehot(tok)
        with torch.no_grad():
            yhat = interpret(self.vocab, tok, Y, Xt, consts)
            r2, cx, reward = compute_reward(yhat, yt, tok, self.ss_tot, self.config.eta)

        reward = float(reward[0])
        if not math.isfinite(reward):
            reward = 0.0
        self.n_eval += 1

        return dict(tok=tok[0].clone(), consts=consts.clone(), r2=float(r2[0]), complexity=int(cx[0]), reward=reward)

    def evaluate_ops(self, ops):
        key = tuple(ops)
        rec = self.cache.get(key)

        if rec is None:
            rec = self.eval_new(key)
            if len(self.cache) >= self.cache_max:
                self.cache.clear()
            self.cache[key] = rec
        reward = rec["reward"]

        if self.iter_best is None or reward > self.iter_best["reward"]:
            self.iter_best = rec
        if self.best is None or reward > self.best["reward"]:
            self.best = dict(tok=rec["tok"].clone(), consts=rec["consts"].clone(),
                             r2=rec["r2"], complexity=rec["complexity"], reward=reward)
            self.eqtree = decode(self.vocab, self.best["tok"], self.best["consts"])

        return reward

    def predict(self, Xt):
        tok = self.best["tok"].unsqueeze(0)
        with torch.no_grad():
            yhat = interpret(self.vocab, tok, self.ops.onehot(tok), Xt, self.best["consts"])
        return yhat[0].cpu().numpy()

    def refine_constants(self, Xt, yt, max_iter=100):
        if self.best is None:
            return

        b = self.best
        tok = b["tok"].unsqueeze(0)
        if self.vocab.const_id is None or not bool((tok == self.vocab.const_id).any()):
            return

        c = self.fit_consts(tok, Xt, yt, max_iter=max_iter)
        with torch.no_grad():
            yhat = interpret(self.vocab, tok, self.ops.onehot(tok), Xt, c)
            r2, cx, reward = compute_reward(yhat, yt, tok, self.ss_tot, self.config.eta)

        if float(r2[0]) >= b["r2"]:
            b.update(consts=c, r2=float(r2[0]), reward=float(reward[0]))
            self.eqtree = decode(self.vocab, b["tok"], b["consts"])

    def forward(self, Xt, yt):
        Xt, yt = Xt.to(self.device), yt.to(self.device)
        self.data = (Xt, yt)

        if self.config.use_sample_batch:
            Xb, yb, inner_b = self.sample_batch(Xt, yt)
        else:
            Xb, yb, inner_b = Xt, yt, self.inner
        self.fit_data = (Xb, yb)
        self.cache.clear()

        self.iter_best = None
        for _ in range(self.n_search):
            self.tree.search()
        self.n_nodes = self.tree.total_nodes

        best_r2 = float(self.best["r2"]) if self.best is not None else 0.0

        return 0.0, best_r2, self.eqtree
