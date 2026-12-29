# -*- coding: utf-8 -*-
from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn as nn

from utils.utils import PAD, interpret, decode, name_of
from seq_deal.sequence_ops import SequenceOps
from seq_deal.vocab import Vocab

class Individual:

    def __init__(self, tok, vals):
        self.tok = list(tok)
        self.vals = list(vals)
        self.complexity = len(self.tok)
        self.nmse = None
        self.r2 = None
        self.fitness = None

    def copy(self):
        c = Individual(self.tok, self.vals)
        c.nmse, c.r2, c.fitness = self.nmse, self.r2, self.fitness
        return c


class GP(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.config = args
        self.device = torch.device(self.config.device)

        self.variables = [name_of(v) for v in self.config.variables]
        self.binary = list(self.config.binary)
        self.unary = list(self.config.unary)

        self.vocab = Vocab(self.variables, self.binary, self.unary, self.config.max_params > 0, self.device)
        self.ops = SequenceOps(self.vocab, self.config.max_len, self.config.max_params, self.device)
        self.arity = self.vocab.arity.tolist()
        self.n_nodes = self.config.population_size

        self.method_probs = {
            "crossover": float(self.config.p_crossover),
            "subtree-mutation": float(self.config.p_subtree_mutation),
            "hoist-mutation": float(self.config.p_hoist_mutation),
            "point-mutation": float(self.config.p_point_mutation),
        }
        assert sum(self.method_probs.values()) <= 1, "crossover+mutation 概率之和必须 <= 1"
        self.method_probs["reproduction"] = max(0.0, 1.0 - sum(self.method_probs.values()))

        self.rng = np.random.default_rng(self.config.random_seed)
        self.population = None
        self.eqtree, self.best = None, None
        self.ss_tot, self.y_var, self.inner = None, None, None
        self.protect = 0
        self.prefix_tok, self.prefix_vals = [], []

    def reset(self):
        rs = getattr(self.config, "random_state", None)
        self.rng = np.random.default_rng(rs)
        self.population = None
        self.best = None
        self.eqtree = None

    def init_models(self, Xt, yt):
        self.reset()
        self.ss_tot = ((yt - yt.mean()) ** 2).sum().clamp(min=1e-12)
        self.y_var = yt.var(unbiased=False).clamp(min=1e-12)
        self.inner = self.inner_mask(Xt)
        self.init_population(Xt, yt)

    def inner_mask(self, Xt):
        lo = Xt.min(dim=1, keepdim=True).values
        hi = Xt.max(dim=1, keepdim=True).values
        mid = (hi + lo) / 2
        half = ((hi - lo) / 2).clamp(min=1e-12)
        radius = ((Xt - mid).abs() / half).amax(0)
        inner = radius <= radius.median()
        return inner if int(inner.sum()) >= 6 else torch.ones_like(inner)

    def const_val(self):
        return float(self.rng.uniform(*self.config.const_range))

    def rand_leaf(self, n_const_used):
        vc = self.vocab
        leaves = list(vc.var_ids)
        if vc.const_id is not None and n_const_used < self.config.max_params:
            leaves.append(vc.const_id)
        t = int(self.rng.choice(leaves))
        return t, (self.const_val() if t == vc.const_id else 0.0)

    def flatten(self, node, toks, vals):
        toks.append(node[0])
        vals.append(node[1])
        for ch in node[2]:
            self.flatten(ch, toks, vals)

    def random_tree(self):
        vc, ar = self.vocab, self.arity
        ops = list(vc.bin_ids) + list(vc.un_ids)
        full = self.rng.random() < self.config.full_prob
        max_depth = int(self.rng.integers(*self.config.depth_range))
        op_prob = 1.0 if full else len(ops) / (len(vc.variables) + len(ops))

        limit = self.config.max_len - self.protect
        t = int(self.rng.choice(ops))
        root = [t, 0.0, []]
        placed, n_const = 1, 0
        queue = [(root, 1) for _ in range(ar[t])]

        while queue:
            parent, depth = queue.pop(0)
            pending = len(queue)
            node = None
            if depth < max_depth and self.rng.random() < op_prob:
                cand = [o for o in ops if placed + 1 + pending + ar[o] <= limit]
                if cand:
                    o = int(self.rng.choice(cand))
                    node = [o, 0.0, []]
                    queue.extend((node, depth + 1) for _ in range(ar[o]))
            if node is None:
                lt, lv = self.rand_leaf(n_const)
                if lt == vc.const_id:
                    n_const += 1
                node = [lt, lv, []]
            placed += 1
            parent[2].append(node)

        toks, vals = [], []
        self.flatten(root, toks, vals)
        return toks, vals

    def subtree_end(self, tok, i):
        need, j = 1, i
        while need > 0:
            need += self.arity[tok[j]] - 1
            j += 1
        return j

    def pick_node(self, tok):
        probs = np.array([0.0 if i < self.protect else (0.9 if self.arity[t] > 0 else 0.1)
                          for i, t in enumerate(tok)], dtype=np.float64)
        return int(self.rng.choice(len(tok), p=probs / probs.sum()))

    def make_child(self, tok, vals, fallback):
        if len(tok) > self.config.max_len:
            return fallback.copy()
        cid = self.vocab.const_id
        if cid is not None:
            seen = 0
            for i, t in enumerate(tok):
                if t == cid:
                    seen += 1
                    if seen > self.config.max_params:
                        tok[i] = int(self.rng.choice(self.vocab.var_ids))
                        vals[i] = 0.0
        return Individual(tok, vals)

    def init_population(self, Xt, yt):
        pop = []
        for _ in range(self.config.population_size):
            tok, vals = self.with_prefix(*self.random_tree())
            pop.append(Individual(tok, vals))
        self.evaluate(pop, Xt, yt)
        self.population = pop

    def with_prefix(self, tok, vals):
        tok = list(self.prefix_tok) + list(tok)
        vals = list(self.prefix_vals) + list(vals)
        cid = self.vocab.const_id
        if cid is not None:
            seen = 0
            for i, t in enumerate(tok):
                if t == cid:
                    seen += 1
                    if seen > self.config.max_params:
                        tok[i] = int(self.rng.choice(self.vocab.var_ids))
                        vals[i] = 0.0
        return tok, vals

    def set_form(self, prefix_tok, prefix_vals, Xt, yt, seeds=None):
        self.prefix_tok = [int(t) for t in prefix_tok]
        self.prefix_vals = [float(v) for v in prefix_vals]
        self.protect = len(self.prefix_tok)
        self.population = None
        self.best = None
        self.eqtree = None
        self.init_population(Xt, yt)
        if seeds:
            k = min(len(seeds), len(self.population))
            inds = [Individual(list(t), list(v)) for t, v in seeds[:k]]
            self.evaluate(inds, Xt, yt)
            self.population[:k] = inds

    def consts_vec(self, ind):
        K = max(1, self.config.max_params)
        out = np.zeros(K, dtype=np.float64)
        cid = self.vocab.const_id
        if cid is not None:
            cv = [v for t, v in zip(ind.tok, ind.vals) if t == cid][:K]
            out[:len(cv)] = cv
        return out

    _consts_vec = consts_vec

    def pack(self, inds):
        B, L = len(inds), self.config.max_len
        arr = np.full((B, L), PAD, dtype=np.int64)
        for b, ind in enumerate(inds):
            arr[b, :len(ind.tok)] = ind.tok
        consts = np.stack([self.consts_vec(ind) for ind in inds], 0)
        tok = torch.as_tensor(arr, device=self.device)
        consts = torch.as_tensor(consts, device=self.device, dtype=torch.float32)
        return tok, consts

    def evaluate(self, inds, Xt, yt, chunk=256):
        for st in range(0, len(inds), chunk):
            sub = inds[st:st + chunk]
            tok, consts = self.pack(sub)
            Y = self.ops.onehot(tok)
            with torch.no_grad():
                yhat = interpret(self.vocab, tok, Y, Xt, consts)
                ss_res = ((yhat - yt) ** 2).sum(1)
                nmse = torch.nan_to_num(ss_res / self.ss_tot, nan=1e6, posinf=1e6, neginf=1e6)
            nmse = nmse.detach().cpu().numpy().astype(np.float64)

            for ind, m in zip(sub, nmse):
                ind.complexity = len(ind.tok)
                ind.nmse = float(m)
                ind.r2 = float(np.clip(1.0 - m, 0.0, 1.0))
                fit = (self.config.eta ** ind.complexity) / (1.0 + ind.nmse)
                ind.fitness = float(fit) if np.isfinite(fit) else 0.0

    def ind_to_best(self, ind):
        tok = torch.full((self.config.max_len,), PAD, dtype=torch.long, device=self.device)
        tok[:len(ind.tok)] = torch.as_tensor(ind.tok, dtype=torch.long, device=self.device)
        consts = torch.as_tensor(self.consts_vec(ind), device=self.device, dtype=torch.float32)

        return dict(tok=tok, consts=consts, r2=float(ind.r2), nmse=float(ind.nmse),
                    complexity=int(ind.complexity), reward=float(ind.fitness), fitness=float(ind.fitness))

    def best_to_ind(self):
        b = self.best
        tok = [int(t) for t in b["tok"].tolist() if t != PAD]
        cid = self.vocab.const_id
        cv = b["consts"].detach().cpu().tolist()
        vals, k = [], 0
        for t in tok:
            if cid is not None and t == cid:
                vals.append(float(cv[min(k, len(cv) - 1)]))
                k += 1
            else:
                vals.append(0.0)
        ind = Individual(tok, vals)
        ind.r2, ind.nmse, ind.fitness = b["r2"], b["nmse"], b["fitness"]
        return ind

    def refine_constants(self, Xt, yt, max_iter=100):
        if self.best is None:
            return
        cid = self.vocab.const_id
        if cid is None or not bool((self.best["tok"] == cid).any()):
            return
        ind = self.best_to_ind()
        if not self.fit_consts(ind, Xt, yt, max_iter=max_iter):
            return
        self.evaluate([ind], Xt, yt)
        if ind.r2 >= self.best["r2"]:
            self.best = self.ind_to_best(ind)
            self.eqtree = decode(self.vocab, self.best["tok"], self.best["consts"])

    def fit_consts(self, ind, Xt, yt, max_iter=50):
        cid = self.vocab.const_id
        if cid is None:
            return False
        tok, _ = self.pack([ind])
        Y = self.ops.onehot(tok)
        c = torch.as_tensor(self.consts_vec(ind), device=self.device, dtype=torch.float32).clone()
        c.requires_grad_(True)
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
            return False
        if not bool(torch.isfinite(c).all()):
            return False

        cv = c.detach().cpu().numpy().tolist()
        k = 0
        for i, t in enumerate(ind.tok):
            if t == cid and k < len(cv):
                ind.vals[i] = float(cv[k])
                k += 1
        return True

    def tournament(self, population, num):
        fit = np.array([p.fitness for p in population], dtype=np.float64)
        idx = self.rng.integers(0, len(population), size=(num, self.config.tournament_size))
        win = idx[np.arange(num), fit[idx].argmax(1)]
        return [population[int(i)] for i in win]

    def crossover(self, parent, donor):
        s = self.pick_node(parent.tok)
        e = self.subtree_end(parent.tok, s)
        ds = self.pick_node(donor.tok)
        de = self.subtree_end(donor.tok, ds)
        tok = parent.tok[:s] + donor.tok[ds:de] + parent.tok[e:]
        vals = parent.vals[:s] + donor.vals[ds:de] + parent.vals[e:]
        return self.make_child(tok, vals, parent)

    def subtree_mutation(self, parent):
        s = self.pick_node(parent.tok)
        e = self.subtree_end(parent.tok, s)
        rt, rv = self.random_tree()
        tok = parent.tok[:s] + rt + parent.tok[e:]
        vals = parent.vals[:s] + rv + parent.vals[e:]
        return self.make_child(tok, vals, parent)

    def hoist_mutation(self, parent):
        s = self.pick_node(parent.tok)
        e = self.subtree_end(parent.tok, s)
        p = self.protect
        return self.make_child(parent.tok[:p] + parent.tok[s:e], parent.vals[:p] + parent.vals[s:e], parent)

    def point_mutation(self, parent):
        vc = self.vocab
        tok, vals = list(parent.tok), list(parent.vals)
        n_c = tok.count(vc.const_id) if vc.const_id is not None else 0
        for i, t in enumerate(tok):
            if i < self.protect or self.rng.random() >= self.config.p_point_replace:
                continue
            k = self.arity[t]
            if k == 0:
                leaves = list(vc.var_ids)
                if vc.const_id is not None and (t == vc.const_id or n_c < self.config.max_params):
                    leaves.append(vc.const_id)
                nt = int(self.rng.choice(leaves))
                if t == vc.const_id and nt != vc.const_id:
                    n_c -= 1
                elif t != vc.const_id and nt == vc.const_id:
                    n_c += 1
                tok[i] = nt
                vals[i] = self.const_val() if nt == vc.const_id else 0.0
            elif k == 1 and vc.un_ids:
                tok[i] = int(self.rng.choice(vc.un_ids))
            elif k == 2 and vc.bin_ids:
                tok[i] = int(self.rng.choice(vc.bin_ids))
        return Individual(tok, vals)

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

    def evolve(self, population, Xfit, yfit, Xeval, yeval):
        children = []
        top_k = sorted(population, key=lambda x: x.fitness, reverse=True)[:self.config.elitism_k]
        children.extend(ind.copy() for ind in top_k)

        names = list(self.method_probs.keys())
        cum = np.cumsum(list(self.method_probs.values()))
        cid = self.vocab.const_id

        new = []
        for parent in self.tournament(population, self.config.population_size - self.config.elitism_k):
            m = min(int(np.searchsorted(cum, self.rng.random())), len(names) - 1)
            method = names[m]
            if method == "crossover":
                donor = self.tournament(population, 1)[0]
                child = self.crossover(parent, donor)
            elif method == "subtree-mutation":
                child = self.subtree_mutation(parent)
            elif method == "hoist-mutation":
                child = self.hoist_mutation(parent)
            elif method == "point-mutation":
                child = self.point_mutation(parent)
            else:
                child = parent.copy()

            n_c = child.tok.count(cid) if cid is not None else 0
            if self.rng.random() < self.config.bfgs_prob and 0 < n_c <= self.config.max_params:
                if self.fit_consts(child, Xfit, yfit, max_iter=self.config.bfgs_iter):
                    child.fitness = None
            new.append(child)

        self.evaluate([c for c in new if c.fitness is None], Xeval, yeval)
        children.extend(new)
        return children

    def predict(self, Xt):
        tok = self.best["tok"].unsqueeze(0)
        with torch.no_grad():
            yhat = interpret(self.vocab, tok, self.ops.onehot(tok), Xt, self.best["consts"])
        return yhat[0].cpu().numpy()

    def forward(self, Xt, yt):
        Xt, yt = Xt.to(self.device), yt.to(self.device)
        if self.population is None:
            self.init_population(Xt, yt)

        if self.config.use_sample_batch:
            Xb, yb, inner_b = self.sample_batch(Xt, yt)
        else:
            Xb, yb, inner_b = Xt, yt, self.inner
        self.population = self.evolve(self.population, Xb, yb, Xt, yt)
        cur = max(self.population, key=lambda x: x.fitness)

        cur_best = self.ind_to_best(cur)
        cur_eqtree = decode(self.vocab, cur_best["tok"], cur_best["consts"])

        if self.best is None or cur_best["fitness"] > self.best["fitness"]:
            self.best = cur_best
            self.eqtree = cur_eqtree

        best_r2 = float(self.best["r2"]) if self.best is not None else 0.0

        return 0.0, best_r2, self.eqtree
