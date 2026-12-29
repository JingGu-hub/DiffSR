from __future__ import annotations

import copy
import logging
import math
import sys
from contextlib import contextmanager

import numpy as np
import sympy as sy
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from utils.constant_utils import pdiv
from utils.utils import name_of

_logger = logging.getLogger("eql")

UNITS = {
    "id":       (lambda a, b: a, 1),
    "sin":      (lambda a, b: torch.sin(a), 1),
    "cos":      (lambda a, b: torch.cos(a), 1),
    "square":   (lambda a, b: a * a, 1),
    "cube":     (lambda a, b: a * a * a, 1),
    "log_reg":  (lambda a, b: torch.log(torch.clamp(a + 1.0, min=1e-3)), 1),
    "exp_reg":  (lambda a, b: torch.exp(a.clamp(max=10.0)) - 1.0, 1),
    "sqrt_reg": (lambda a, b: torch.sqrt(a.abs() + 1e-8), 1),
    "mul":      (lambda a, b: a * b, 2),
    "div_reg":  (lambda a, b: pdiv(a, b), 2),
}

SYMPY_FN = {
    "id":       lambda a, b: a,
    "sin":      lambda a, b: sy.sin(a),
    "cos":      lambda a, b: sy.cos(a),
    "square":   lambda a, b: a ** 2,
    "cube":     lambda a, b: a ** 3,
    "log_reg":  lambda a, b: sy.log(a + 1),
    "exp_reg":  lambda a, b: sy.exp(a) - 1,
    "sqrt_reg": lambda a, b: sy.sqrt(sy.Abs(a)),
    "mul":      lambda a, b: a * b,
    "div_reg":  lambda a, b: a / b,
}

_ALIAS = {"sqrt": "sqrt_reg", "log": "log_reg", "exp": "exp_reg", "div": "div_reg",
          "mul": "mul", "sin": "sin", "cos": "cos", "square": "square", "cube": "cube", "id": "id"}


def unit_names_from_args(args):
    names = ["id"]
    for n in list(args.unary) + list(args.binary):
        a = _ALIAS.get(name_of(n).lower())
        if a is not None and a not in names:
            names.append(a)
    return names


class EQLNet(nn.Module):
    def __init__(self, d_in, n_layers, n_nodes, units):
        super().__init__()
        self.d_in, self.n_layers, self.n_nodes = d_in, n_layers, n_nodes
        self.units = list(units)
        self.fns = [UNITS[u][0] for u in self.units]
        self.W = nn.ParameterList()
        self.b = nn.ParameterList()
        in_dim = d_in
        for l in range(n_layers):
            std = math.sqrt(1.0 / (in_dim + 2 * n_nodes))
            self.W.append(nn.Parameter(torch.randn(n_nodes, 2, in_dim) * std))
            self.b.append(nn.Parameter(torch.empty(n_nodes, 2).uniform_(-0.1, 0.1)))
            self.register_buffer(f"keep{l}", torch.ones(n_nodes, 2, in_dim))
            in_dim = n_nodes
        self.Wo = nn.Parameter(torch.randn(n_nodes) * math.sqrt(1.0 / (n_nodes + 1)))
        self.bo = nn.Parameter(torch.zeros(1))
        self.register_buffer("keep_o", torch.ones(n_nodes))

    def forward(self, X, Y):
        n = self.n_nodes
        h = None
        for l in range(self.n_layers):
            W = self.W[l] * getattr(self, f"keep{l}")
            if l == 0:
                z = torch.einsum("kcj,jn->kcn", W, X)
            else:
                z = torch.einsum("kcj,bjn->bkcn", W, h)
            z = z + self.b[l].unsqueeze(-1)
            za, zb = z[..., 0, :], z[..., 1, :]
            F = torch.stack([fn(za, zb) for fn in self.fns], dim=-2)
            F = torch.nan_to_num(F, nan=0.0, posinf=1e5, neginf=-1e5)
            y = Y[:, l * n:(l + 1) * n]
            if l == 0:
                h = torch.einsum("bkt,ktn->bkn", y, F)
            else:
                h = torch.einsum("bkt,bktn->bkn", y, F)

        return torch.einsum("k,bkn->bn", self.Wo * self.keep_o, h) + self.bo

    def l1(self):
        reg = sum((self.W[l].abs() * getattr(self, f"keep{l}")).sum() for l in range(self.n_layers))
        return reg + (self.Wo.abs() * self.keep_o).sum()

    @torch.no_grad()
    def set_masks(self, thresh):
        for l in range(self.n_layers):
            keep = getattr(self, f"keep{l}")
            keep.mul_((self.W[l].abs() >= thresh).to(keep.dtype))
        self.keep_o.mul_((self.Wo.abs() >= thresh).to(self.keep_o.dtype))

    @torch.no_grad()
    def reset_masks(self):
        for l in range(self.n_layers):
            getattr(self, f"keep{l}").fill_(1.0)
        self.keep_o.fill_(1.0)

    @torch.no_grad()
    def export(self):
        return dict(
            W=[(self.W[l] * getattr(self, f"keep{l}")).cpu().numpy().astype(np.float64) for l in range(self.n_layers)],
            b=[self.b[l].cpu().numpy().astype(np.float64) for l in range(self.n_layers)],
            Wo=(self.Wo * self.keep_o).cpu().numpy().astype(np.float64),
            bo=self.bo.cpu().numpy().astype(np.float64),
        )


def net_to_sympy(ex, units, arch, digits=2):
    Ws, bs, wo, bo = ex["W"], ex["b"], ex["Wo"], ex["bo"]
    n_layers, n = len(Ws), Ws[0].shape[0]
    d_in = Ws[0].shape[2]
    xs = sy.symbols("x:%d" % d_in)
    cache = {}

    def node(l, k):
        if (l, k) in cache:
            return cache[(l, k)]
        name = units[int(arch[l * n + k])]
        arity = UNITS[name][1]

        def z(c):
            e = float(bs[l][k, c])
            for j in range(Ws[l].shape[2]):
                w = float(Ws[l][k, c, j])
                if w != 0.0:
                    e = e + w * (xs[j] if l == 0 else node(l - 1, j))
            return e

        za = z(0)
        zb = z(1) if arity == 2 else 0.0
        out = SYMPY_FN[name](za, zb)
        cache[(l, k)] = out
        return out

    expr = float(bo[0])
    for k in range(n):
        w = float(wo[k])
        if w != 0.0:
            expr = expr + w * node(n_layers - 1, k)
    expr = sy.sympify(expr)
    try:
        expr = sy.expand(expr)
    except Exception:
        pass
    if digits is not None:
        def snap(a):
            v = round(float(a), digits)
            return sy.Integer(int(v)) if v == int(v) else sy.Float(v)
        expr = expr.xreplace({a: snap(a) for a in expr.atoms(sy.Float)})
    return expr

def expr_to_str(expr):
    return str(expr).replace("Abs(", "abs(")

def expr_size(expr):
    return sum(1 for _ in sy.preorder_traversal(expr))

_PATCH_MODULES = ("models.gp", "models.dgp", "models.dmcts", "models.mcts")

@contextmanager
def interpret_patch(fn):
    saved = []
    for name in _PATCH_MODULES:
        m = sys.modules.get(name)
        if m is not None and hasattr(m, "interpret"):
            saved.append((m, m.interpret))
            m.interpret = fn
    try:
        yield
    finally:
        for m, old in saved:
            m.interpret = old


class EQL(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.config = args
        self.device = torch.device(args.device)
        self.variables = [name_of(v) for v in args.variables]
        g = lambda k, d: getattr(args, k, d)

        self.units = unit_names_from_args(args)
        self.T = len(self.units)
        self.n_layers = int(g("eql_layers", 2))
        self.n_nodes = int(g("eql_nodes", 8))
        self.L = self.n_layers * self.n_nodes
        self.steps = int(g("eql_steps", 50))
        self.batch_size = int(g("eql_batch", 128))
        self.reg = float(g("eql_reg", 1e-4))
        self.mask_thresh = float(g("eql_mask_thresh", 0.01))
        self.round_digits = int(g("eql_round", 2))
        self.grad_clip = float(g("grad_clip", 1.0))
        self.lr = float(g("lr", 1e-3))
        self.stop_r2 = float(g("stop_r2", 0.999999))
        self.n_iter_total = int(g("n_iter", 300))

        self.best = None
        self.best_net = None
        self.eq_dirty = False
        self.eq_cache = None
        self.masked = False

    def round_robin(self):
        return np.array([k % self.T for _ in range(self.n_layers) for k in range(self.n_nodes)], dtype=np.int64)

    def onehot(self, arch):
        a = torch.as_tensor(np.asarray(arch), dtype=torch.long, device=self.device)
        return Fn.one_hot(a, self.T).float().unsqueeze(0)

    def setup_schedule(self, n_iters):
        self.step = 0
        self.total_steps = max(1, n_iters * self.steps)
        self.t1 = self.total_steps // 4
        self.t2 = (self.total_steps * 19) // 20
        self.masked = False
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)

    def init_models(self, Xt, yt):
        Xt, yt = Xt.to(self.device), yt.to(self.device)
        self.d = Xt.shape[0]
        self.net = EQLNet(self.d, self.n_layers, self.n_nodes, self.units).to(self.device)
        self.arch = self.round_robin()
        self.Yfix = self.onehot(self.arch)
        self.ss_tot = ((yt - yt.mean()) ** 2).sum().clamp(min=1e-12)
        self.y_var = yt.var(unbiased=False).clamp(min=1e-12)
        self.best, self.best_net = None, None
        self.eq_dirty, self.eq_cache = False, None
        self.setup_schedule(self.n_iter_total)

    def sample(self, Xt, yt):
        idx = torch.randint(0, Xt.shape[1], (self.batch_size,), device=Xt.device)
        return Xt[:, idx], yt[idx].to(Xt.dtype)

    def train_step(self, Xt, yt):
        xb, yb = self.sample(Xt, yt)
        pred = self.net(xb, self.Yfix)[0]
        loss_fit = ((pred - yb) ** 2).mean() / self.y_var
        loss = loss_fit

        if self.t1 < self.step < self.t2:
            loss = loss + self.reg * self.net.l1()

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip))
        if math.isfinite(gn):
            self.opt.step()

        self.step += 1
        if self.step >= self.t2 and not self.masked:
            self.net.set_masks(self.mask_thresh)
            self.masked = True

        return float(loss_fit.detach()), gn

    @torch.no_grad()
    def evaluate(self, net, Y, Xt, yt):
        pred = net(Xt, Y)[0]
        ss_res = ((pred.double() - yt.double()) ** 2).sum()
        nmse = float(torch.nan_to_num(ss_res / self.ss_tot, nan=1e6, posinf=1e6, neginf=1e6))

        return 1.0 - nmse, nmse

    def set_best(self, net, arch, r2, nmse):
        self.best = dict(r2=float(r2), nmse=float(nmse), arch=np.array(arch).copy(), complexity=-1)
        self.best_net = copy.deepcopy(net)
        self.eq_dirty = True

    @property
    def eqtree(self):
        if self.best is None:
            return None
        if self.eq_dirty:
            try:
                expr = net_to_sympy(self.best_net.export(), self.units, self.best["arch"], self.round_digits)
                self.eq_cache = expr_to_str(expr)
                self.best["complexity"] = expr_size(expr)
            except Exception as e:
                _logger.warning("symbolic extraction failed: %s", e)
                self.eq_cache, self.best["complexity"] = None, -1
            self.eq_dirty = False

        return self.eq_cache

    def current_arch(self):
        return self.best["arch"] if self.best is not None else self.arch

    def refine_constants(self, Xt, yt, max_iter=100):
        if self.best is None:
            return
        Xt, yt = Xt.to(self.device), yt.to(self.device)
        net, Y = self.best_net, self.onehot(self.best["arch"])
        backup = copy.deepcopy(net.state_dict())
        opt = torch.optim.LBFGS(list(net.parameters()), lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            pred = net(Xt, Y)[0]
            loss = ((pred - yt.to(pred.dtype)) ** 2).mean() / self.y_var
            loss.backward()
            return loss

        try:
            opt.step(closure)
        except Exception as e:
            _logger.warning("refine_constants failed: %s", e)
            net.load_state_dict(backup)
            return
        r2, nmse = self.evaluate(net, Y, Xt, yt)
        if math.isfinite(r2) and r2 >= self.best["r2"]:
            self.best.update(r2=float(r2), nmse=float(nmse))
            self.eq_dirty = True
            _logger.info("Refined: R2=%.6f | %s", r2, self.eqtree)
        else:
            net.load_state_dict(backup)

    @torch.no_grad()
    def predict(self, X):
        net = self.best_net if self.best_net is not None else self.net
        return net(X, self.onehot(self.current_arch()))[0].cpu().numpy()

    def forward(self, Xt, yt):
        Xt, yt = Xt.to(self.device), yt.to(self.device)
        loss_v, gn = 0.0, 0.0
        for _ in range(self.steps):
            loss_v, gn = self.train_step(Xt, yt)

        r2, nmse = self.evaluate(self.net, self.Yfix, Xt, yt)
        if self.masked and (self.best is None or r2 > self.best["r2"]):
            self.set_best(self.net, self.arch, r2, nmse)
        if self.best is not None:
            best_r2, eq = self.best["r2"], self.eqtree
        else:
            best_r2, eq = min(r2, self.stop_r2 - 1e-9), None

        return loss_v, best_r2, eq

