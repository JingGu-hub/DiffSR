import copy
import math

import numpy as np
import torch
import torch.nn as nn

from models.dgp import DiffGP
from models.dmcts import DiffMCTS, Node
from models.eql import EQL, interpret_patch
from models.gp import Individual
from utils.utils import EMPTY


class ArchMCTS(DiffMCTS):
    def set_net(self, net):
        self.net = net

    def init_tree(self):
        L = self.config.max_len
        self.root = Node(torch.full((L,), EMPTY, dtype=torch.long, device=self.device))
        self.n_nodes = 1

    def init_models(self, Xt, yt):
        self.init_tree()
        K = max(1, self.config.max_params)
        lo, hi = tuple(self.config.const_range)
        self.consts = nn.Parameter(torch.empty(K, device=self.device).uniform_(lo, hi))
        self.params = list(self.scorer.parameters()) + [self.consts] + list(self.net.parameters())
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

    def expr_str(self, tok, consts, a=1.0, b=0.0):
        return " ".join(self.vocab.names[int(t)] for t in tok.tolist())


class ArchGP(DiffGP):
    def set_net(self, net):
        self.net = net

    def init_models(self, Xt, yt):
        super().init_models(Xt, yt)
        net = getattr(self, "net", None)
        if net is not None:
            self.params = list(self.scorer.parameters()) + list(net.parameters())
            self.opt = torch.optim.Adam(self.params, lr=self.config.lr)

    def random_tree(self):
        return [int(self.rng.choice(self.vocab.var_ids))], [0.0]

    def init_population(self, Xt, yt):
        L = self.config.max_len
        pop = []
        for _ in range(self.config.population_size):
            tok = [int(self.rng.choice(self.vocab.var_ids)) for _ in range(L)]
            pop.append(Individual(tok, [0.0] * L))
        self.evaluate(pop, Xt, yt)
        self.population = pop

    def expr_str(self, tok, consts, a=1.0, b=0.0):
        return " ".join(self.vocab.names[int(t)] for t in tok.tolist())


class EQLSearch(EQL):
    searcher_cls = None

    def __init__(self, args):
        super().__init__(args)
        g = lambda k, d: getattr(args, k, d)
        self.search_frac = min(0.9, max(0.1, float(g("eql_search_frac", 0.6))))
        self.warm_steps = int(g("eql_warm_steps", 20))
        self.search_points = int(g("eql_search_points", 2048))
        self.n_play = int(g("eql_n_playout", 32))
        self.phase = "search"
        self.it = 0
        self.searcher = None

    def interp(self, vocab, tok, Y, Xt, consts, use_center=False):
        return self.net(Xt, Y[..., 2:])

    def searcher_cfg(self):
        c = copy.copy(self.config)
        c.variables = list(self.units)
        c.binary, c.unary = [], []
        c.max_params = 0
        c.max_len = self.L
        c.affine = 0
        c.leftmost_only = True
        c.use_viol_pen = False
        c.n_playout = self.n_play

        return c

    def init_models(self, Xt, yt):
        super().init_models(Xt, yt)
        Xt, yt = Xt.to(self.device), yt.to(self.device)
        N = yt.numel()
        if 0 < self.search_points < N:
            idx = torch.randperm(N, device=self.device)[: self.search_points]
            self.Xs, self.ys = Xt[:, idx], yt[idx]
        else:
            self.Xs, self.ys = Xt, yt
        self.searcher = self.searcher_cls(self.searcher_cfg())
        self.searcher.set_net(self.net)

        with interpret_patch(self.interp):
            self.searcher.init_models(self.Xs, self.ys)
        self.n_search = int(self.search_frac * self.n_iter_total)
        self.phase, self.it = "search", 0

    def current_arch(self):
        if self.best is not None:
            return self.best["arch"]
        if self.phase == "search" and self.searcher is not None and self.searcher.best is not None:
            return (self.searcher.best["tok"].detach().cpu().numpy() - 2).astype(np.int64)
        return self.arch

    def warm(self):
        best = self.searcher.best
        if best is None or self.warm_steps <= 0:
            return
        Y = self.onehot(best["tok"].detach().cpu().numpy() - 2)
        for _ in range(self.warm_steps):
            xb, yb = self.sample(self.Xs, self.ys)
            loss = ((self.net(xb, Y)[0] - yb) ** 2).mean() / self.y_var
            self.searcher.opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip))
            if math.isfinite(gn):
                self.searcher.opt.step()

    def start_refine(self):
        best = self.searcher.best
        self.arch = (best["tok"].detach().cpu().numpy() - 2).astype(np.int64) if best is not None else self.round_robin()
        self.Yfix = self.onehot(self.arch)
        self.net.reset_masks()
        self.setup_schedule(max(1, self.n_iter_total - self.n_search))
        self.best, self.best_net = None, None
        self.eq_dirty, self.eq_cache = False, None
        self.phase = "refine"

    def arch_str(self, names, tok, n_nodes):
        t = [names[int(x)] for x in (tok.tolist() if hasattr(tok, "tolist") else tok)]
        return " ".join("L%d[%s]" % (i // n_nodes + 1, ",".join(t[i:i + n_nodes])) for i in range(0, len(t), n_nodes))

    def forward(self, Xt, yt):
        if self.phase == "search" and self.it >= self.n_search:
            self.start_refine()
        self.it += 1
        if self.phase == "refine":
            return super().forward(Xt, yt)

        with interpret_patch(self.interp):
            loss, r2, _ = self.searcher(self.Xs, self.ys)
            self.warm()
        s = self.arch_str(self.units, self.current_arch(), self.n_nodes)
        return float(loss), min(float(r2), self.stop_r2 - 1e-9), s


class DiffEQL(EQLSearch):
    searcher_cls = ArchMCTS


class DiffGP_EQL(EQLSearch):
    searcher_cls = ArchGP

