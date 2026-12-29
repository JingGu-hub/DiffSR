# -*- coding: utf-8 -*-
from __future__ import annotations

import copy
import logging
import random
import re
import sys
from collections import Counter
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn
from scipy.interpolate import CubicSpline

from models.gp import GP
from seq_deal.sequence_ops import SequenceOps
from seq_deal.vocab import Vocab
from utils.utils import PAD, name_of, compute_reward, decode, to_expr_str
from utils.utils import interpret as _INTERPRET

interpret = _INTERPRET
_logger = logging.getLogger("rsrm")


def parse(tok, arity, i=0):
    t = tok[i]
    i += 1
    ch = []
    for _ in range(arity[t]):
        c, i = parse(tok, arity, i)
        ch.append(c)
    return (t, ch), i


def unparse(node, out):
    out.append(node[0])
    for c in node[1]:
        unparse(c, out)
    return out


_COMM = {"add", "mul", "max", "min"}


def canon(node, names):
    t, ch = node
    if not ch:
        return names[t]
    s = [canon(c, names) for c in ch]
    if names[t] in _COMM:
        s.sort()
    return names[t] + "(" + ",".join(s) + ")"


def flatten_terms(node, names, sign=1, out=None):
    out = [] if out is None else out
    t, ch = node
    nm = names[t]
    if nm == "add":
        flatten_terms(ch[0], names, sign, out)
        flatten_terms(ch[1], names, sign, out)
    elif nm == "sub":
        flatten_terms(ch[0], names, sign, out)
        flatten_terms(ch[1], names, -sign, out)
    elif nm == "neg":
        flatten_terms(ch[0], names, -sign, out)
    else:
        out.append((sign, node))
    return out


def aligned_vals(vocab, tok, consts):
    cid = vocab.const_id
    vals = [0.0] * len(tok)
    if cid is None or len(consts) == 0:
        return vals
    k = 0
    for i, t in enumerate(tok):
        if t == cid:
            vals[i] = float(consts[min(k, len(consts) - 1)])
            k += 1
    return vals


def detect_parity(x, y, esym):
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    keep = np.concatenate([[True], np.diff(xs) > 1e-12])
    xs, ys = xs[keep], ys[keep]
    if xs.size < 8:
        return 0
    m = (-xs >= xs[0]) & (-xs <= xs[-1])
    if m.sum() < 8:
        return 0
    try:
        ym = CubicSpline(xs, ys)(-xs[m])
    except Exception:
        return 0
    y0 = ys[m]
    var = max(float(np.var(ys)), 1e-12)
    if float(np.mean((ym - y0) ** 2)) / var < esym:
        return 1
    if float(np.mean((ym + y0) ** 2)) / var < esym:
        return -1
    return 0


def make_sym_interpret(sign):
    def fn(vocab, tok, Y, Xt, consts, use_center=False):
        a = _INTERPRET(vocab, tok, Y, Xt, consts, use_center=use_center)
        b = _INTERPRET(vocab, tok, Y, -Xt, consts, use_center=use_center)
        return 0.5 * (a + sign * b)
    return fn


_PATCH_MODULES = ("models.gp", "models.dgp", "models.dmcts", "models.mcts", __name__)


@contextmanager
def interpret_patch(fn):
    if fn is None:
        yield
        return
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


class _TNode:
    __slots__ = ("father", "sons", "max_v", "times")

    def __init__(self, father):
        self.father = father
        self.sons = None
        self.max_v = -1e9
        self.times = 0

    def expand(self, sons):
        self.sons = {s: _TNode(self) for s in sons}

    def update(self, v):
        n = self
        while n is not None:
            n.max_v = max(n.max_v, v)
            n = n.father

    def choose_max(self):
        return max(self.sons.items(), key=lambda kv: kv[1].max_v)[0]

    def choose_zero(self, n0):
        st = [a for a, s in self.sons.items() if s.times < n0]
        return random.choice(st) if st else -1


class _QNode:
    __slots__ = ("children", "a", "b")

    def __init__(self, n):
        self.children = {}
        self.a = np.zeros(n)
        self.b = np.zeros(n)


class _DoubleQ:
    def __init__(self, n_actions, lr, gamma, eps):
        self.n, self.lr, self.gamma, self.eps = n_actions, lr, gamma, eps
        self.root = _QNode(n_actions)
        self.cur = self.root

    def clear(self):
        self.cur = self.root

    def choose(self, avail):
        if np.random.uniform() < self.eps:
            v = self.cur.a + self.cur.b
            mask = np.full(self.n, -1e9)
            mask[avail] = 0.0
            v = v + mask
            v = v - v.max()
            p = np.exp(v)
            return int(np.random.choice(self.n, p=p / p.sum()))
        return int(random.choice(avail))

    def child(self, act):
        if act not in self.cur.children:
            self.cur.children[act] = _QNode(self.n)
        return self.cur.children[act]

    def learn(self, act, r, finished):
        nxt = self.child(act)
        if np.random.uniform() <= 0.5:
            tgt = r if finished else r + self.gamma * np.max(nxt.b)
            self.cur.a[act] += self.lr * (tgt - self.cur.a[act])
        else:
            tgt = r if finished else r + self.gamma * np.max(nxt.a)
            self.cur.b[act] += self.lr * (tgt - self.cur.b[act])

    def step(self, act):
        self.cur = self.child(act)


class _Builder:
    def __init__(self, rl):
        self.rl = rl
        self.tokens = []
        self.kids = []
        self.queue = [(-1, -1, 0, 0)]
        self.n_const = 0

    def copy(self):
        b = _Builder.__new__(_Builder)
        b.rl = self.rl
        b.tokens = self.tokens[:]
        b.kids = [k[:] for k in self.kids]
        b.queue = self.queue[:]
        b.n_const = self.n_const
        return b

    def full(self):
        return not self.queue

    def add(self, t):
        p_idx, _, d, tri = self.queue.pop(0)
        idx = len(self.tokens)
        self.tokens.append(t)
        self.kids.append([])
        if p_idx >= 0:
            self.kids[p_idx].append(idx)
        nd = d + 1
        ntri = tri + (1 if t in self.rl.trig else 0)
        for _ in range(self.rl.arity[t]):
            self.queue.append((idx, t, nd, ntri))
        if t == self.rl.const_id:
            self.n_const += 1

    def available(self):
        rl = self.rl
        _, p_tok, d, tri = self.queue[0]
        room = rl.max_f - len(self.tokens) - len(self.queue)
        out = []
        for t in rl.act_ids:
            a = rl.arity[t]
            if a > room:
                continue
            if d > rl.max_height:
                if a != 0:
                    continue
            else:
                if (tri > 0 or d <= 0) and t in rl.trig:
                    continue
                if p_tok >= 0 and ((p_tok == rl.id_exp and t == rl.id_log) or
                                   (p_tok == rl.id_log and t == rl.id_exp)):
                    continue
            if t == rl.const_id and self.n_const >= rl.max_const_f:
                continue
            out.append(t)
        return out

    def to_prefix(self):
        out, stack = [], [0]
        while stack:
            i = stack.pop()
            out.append(self.tokens[i])
            stack.extend(reversed(self.kids[i]))
        return out

class RSRMRL(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.config = args
        self.device = torch.device(args.device)
        self.variables = [name_of(v) for v in args.variables]
        self.vocab = Vocab(self.variables, list(args.binary), list(args.unary), args.max_params > 0, self.device)
        self.ops = SequenceOps(self.vocab, args.max_len, args.max_params, self.device)
        vc = self.vocab
        self.arity = vc.arity.tolist()
        self.names = vc.names
        self.act_ids = vc.action_ids.tolist()
        self.const_id = vc.const_id

        g = lambda k, d: getattr(args, k, d)
        self.eta = float(g("rsrm_eta", 0.99))
        self.n0 = int(g("rsrm_n0", 3))
        self.max_height = int(g("rsrm_max_height", 10))
        self.max_const = int(g("rsrm_max_const", 8))
        self.min_len = int(g("rsrm_min_len", 5))
        self.const_iter = int(g("rsrm_const_iter", 20))
        self.q_lr = float(g("rsrm_q_lr", 1e-3))
        self.q_gamma = float(g("rsrm_q_discount", 0.95))
        self.q_eps = float(g("rsrm_q_epsilon", 0.6))

        self.trig = {i for i, n in enumerate(self.names) if n in ("sin", "cos")}
        self.id_exp = self.names.index("exp") if "exp" in self.names else -1
        self.id_log = self.names.index("log") if "log" in self.names else -1

        self.prefix_tok = []
        self.prefix_vals = []
        self.prefix_const_vals = []
        self.max_f = args.max_len
        self.max_const_f = self.max_const
        self.tree = _TNode(None)
        self.dq = _DoubleQ(vc.V, self.q_lr, self.q_gamma, self.q_eps)
        self.expressions = {}
        self.best = None
        self.eqtree = None
        self.n_nodes = 1
        self.X = self.y = None

    def bind(self, Xt, yt):
        self.X = Xt.to(self.device)
        self.y = yt.to(self.device).to(self.X.dtype)
        self.ss_tot = ((self.y - self.y.mean()) ** 2).sum().clamp(min=1e-12)
        self.y_var = self.y.var(unbiased=False).clamp(min=1e-12)

    def init_models(self, Xt, yt):
        self.set_form([], [], Xt, yt)

    def set_form(self, prefix_tok, prefix_vals, Xt, yt):
        self.bind(Xt, yt)
        cid = self.const_id
        self.prefix_tok = [int(t) for t in prefix_tok]
        self.prefix_vals = [float(v) for v in prefix_vals]
        self.prefix_const_vals = [v for t, v in zip(self.prefix_tok, self.prefix_vals) if cid is not None and t == cid]
        self.max_f = self.config.max_len - len(self.prefix_tok)
        self.max_const_f = max(0, min(self.max_const, self.config.max_params - len(self.prefix_const_vals)))
        self.tree = _TNode(None)
        self.dq = _DoubleQ(self.vocab.V, self.q_lr, self.q_gamma, self.q_eps)
        self.expressions = {}
        self.best = None
        self.eqtree = None
        self.n_nodes = 1

    def fit_eval(self, full):
        vc, cfg = self.vocab, self.config
        K = max(1, cfg.max_params)
        L = cfg.max_len
        tok = torch.full((1, L), PAD, dtype=torch.long, device=self.device)
        tok[0, :len(full)] = torch.tensor(full, dtype=torch.long, device=self.device)
        Y = self.ops.onehot(tok)
        n_c = full.count(self.const_id) if self.const_id is not None else 0

        c = torch.zeros(K, device=self.device, dtype=self.X.dtype)
        if n_c > 0:
            init = list(self.prefix_const_vals) + [random.gauss(0.0, 1.0) for _ in range(max(0, n_c - len(self.prefix_const_vals)))]
            init = init[:K]
            c[:len(init)] = torch.tensor(init, device=self.device, dtype=self.X.dtype)
            c0 = c.clone()
            c.requires_grad_(True)
            opt = torch.optim.LBFGS([c], lr=1.0, max_iter=self.const_iter, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                yh = interpret(vc, tok, Y, self.X, c)[0]
                loss = ((yh - self.y) ** 2).mean() / self.y_var
                loss.backward()
                return loss

            try:
                opt.step(closure)
            except Exception as e:
                _logger.debug("const fit failed: %s", e)
            if not bool(torch.isfinite(c).all()):
                c = c0
            c = c.detach()

        with torch.no_grad():
            yh = interpret(vc, tok, Y, self.X, c)[0]
            nmse = float(torch.nan_to_num(((yh - self.y) ** 2).sum() / self.ss_tot, nan=1e6, posinf=1e6, neginf=1e6))
        f_len = len(full) - len(self.prefix_tok)
        reward = (self.eta ** f_len) / (1.0 + float(np.sqrt(max(nmse, 0.0))))
        ent = dict(tok=list(full), vals=aligned_vals(vc, full, c.cpu().tolist()), nmse=nmse, reward=reward)
        self.expressions[tuple(full)] = ent
        if self.best is None or reward > self.best["reward"]:
            self.best = ent
            self.eqtree = decode(vc, tok[0].detach().clone(), c)
        return ent

    def reward(self, b):
        full = self.prefix_tok + b.to_prefix()
        if len(full) - len(self.prefix_tok) <= self.min_len:
            return 0.0
        ent = self.expressions.get(tuple(full))
        if ent is None:
            ent = self.fit_eval(full)
        return ent["reward"]

    def predict(self, b):
        c = b.copy()
        while not c.full():
            c.add(random.choice(c.available()))
        return self.reward(c)

    def episode(self):
        b = _Builder(self)
        node = self.tree
        self.dq.clear()
        while node.sons is not None and not b.full():
            a = node.choose_max()
            b.add(a)
            node = node.sons[a]
            node.times += 1
            self.dq.step(a)
        if b.full():
            node.update(self.reward(b))
            return
        last = 0.0
        while not b.full():
            if node.sons is None:
                avail = b.available()
                node.expand(avail)
                self.n_nodes += len(avail)
            a = node.choose_zero(self.n0)
            if a < 0:
                a = self.dq.choose(list(node.sons.keys()))
            b.add(a)
            node = node.sons[a]
            node.times += 1
            done = b.full()
            r = self.reward(b) if done else self.predict(b)
            self.dq.learn(a, r, done)
            self.dq.step(a)
            last = r
        node.update(last)

    def forward(self, Xt=None, yt=None):
        self.episode()
        best_r2 = max(0.0, 1.0 - self.best["nmse"]) if self.best is not None else 0.0
        return 0.0, best_r2, self.eqtree

    def candidates(self, k):
        return sorted(self.expressions.values(), key=lambda e: e["nmse"])[:k]

def collect_candidates(model, k):
    pop = getattr(model, "population", None)
    if isinstance(pop, list):
        top = sorted(pop, key=lambda p: p.fitness, reverse=True)[:k]
        return [dict(tok=list(p.tok), vals=list(p.vals), nmse=float(p.nmse), reward=float(p.fitness)) for p in top]
    return model.candidates(k)


class RSRM(nn.Module):
    DIFFERENTIABLE = False

    def __init__(self, args):
        super().__init__()
        cfg = self.config = args
        self.device = torch.device(cfg.device)
        self.variables = [name_of(v) for v in cfg.variables]
        self.vocab = Vocab(self.variables, list(cfg.binary), list(cfg.unary), cfg.max_params > 0, self.device)
        self.ops = SequenceOps(self.vocab, cfg.max_len, cfg.max_params, self.device)
        self.arity = self.vocab.arity.tolist()
        self.names = self.vocab.names

        g = lambda k, d: getattr(cfg, k, d)
        self.rl_rounds = int(g("rsrm_rl_rounds", 50))
        self.gp_rounds = int(g("rsrm_gp_rounds", 30))
        self.rl_keep = int(g("rsrm_rl_keep", 250))
        self.hof_size = int(g("rsrm_hof", 20))
        self.search_points = int(g("rsrm_search_points", 4096))
        self.msdb_n = int(g("rsrm_msdb_n", 10))
        self.expr_ratio = float(g("rsrm_expr_ratio", 0.1))
        self.token_ratio = float(g("rsrm_token_ratio", 0.5))
        self.min_f = int(g("rsrm_min_f", 4))
        self.forms = set(g("rsrm_forms", ("Add", "Mul", "Pow")))
        self.esym = float(g("rsrm_esym", 1e-5))
        self.use_parity = bool(g("rsrm_parity", True))
        self.stop_r2 = float(g("stop_r2", 0.999999))
        self.use_affine = bool(self.DIFFERENTIABLE and getattr(cfg, "affine", 0))

        self.parity = 0
        self.sym_fn = None
        self.prefix_tok = []
        self.prefix_vals = []
        self.best = None
        self.eqtree = None
        self.n_nodes = 1
        self.inner = None

        self.rl, self.gp = self.build_searchers()

    def gp_args(self):
        a = copy.copy(self.config)
        g = lambda k, d: getattr(self.config, k, d)
        a.population_size = int(g("rsrm_gp_pop", 200))
        a.tournament_size = int(g("rsrm_tournsize", 10))
        a.elitism_k = int(g("rsrm_gp_elite", self.hof_size))
        a.p_crossover = 0.5
        a.p_subtree_mutation = a.p_hoist_mutation = a.p_point_mutation = 0.16
        a.bfgs_prob = float(g("rsrm_gp_bfgs_prob", 0.1))
        return a

    def build_searchers(self):
        return RSRMRL(self.config), GP(self.gp_args())

    def init_models(self, Xt, yt):
        cfg = self.config
        Xt, yt = Xt.to(self.device), yt.to(self.device)
        self.Xf, self.yf = Xt, yt
        self.ss_tot = ((yt - yt.mean()) ** 2).sum().clamp(min=1e-12)
        self.y_var = yt.var(unbiased=False).clamp(min=1e-12)

        lo = Xt.min(dim=1, keepdim=True).values
        hi = Xt.max(dim=1, keepdim=True).values
        mid, half = (hi + lo) / 2, ((hi - lo) / 2).clamp(min=1e-12)
        radius = ((Xt - mid).abs() / half).amax(0)
        inner = radius <= radius.median()
        self.inner = inner if int(inner.sum()) >= 6 else torch.ones_like(inner)

        self.parity, self.sym_fn = 0, None
        if self.use_parity and Xt.shape[0] == 1:
            self.parity = detect_parity(Xt[0].detach().cpu().numpy().astype(np.float64),
                                        yt.detach().cpu().numpy().astype(np.float64), self.esym)
            if self.parity != 0:
                self.sym_fn = make_sym_interpret(self.parity)
                _logger.info("parity detected: %s", "even" if self.parity > 0 else "odd")

        N = yt.numel()
        if 0 < self.search_points < N:
            idx = torch.randperm(N, device=self.device)[: self.search_points]
            self.Xs, self.ys = Xt[:, idx], yt[idx]
        else:
            self.Xs, self.ys = Xt, yt

        self.prefix_tok, self.prefix_vals = [], []
        self.best, self.eqtree = None, None
        with interpret_patch(self.sym_fn):
            self.rl.init_models(self.Xs, self.ys)
            self.gp.init_models(self.Xs, self.ys)

    def interp(self, tok, X, consts):
        fn = self.sym_fn or _INTERPRET
        return fn(self.vocab, tok, self.ops.onehot(tok), X, consts)

    def affine_full(self, yhat, y=None):
        B = yhat.shape[0]
        if not self.use_affine:
            return yhat, yhat.new_ones(B), yhat.new_zeros(B)
        y = self.yf if y is None else y
        yh = torch.nan_to_num(yhat.double(), nan=0.0, posinf=1e12, neginf=-1e12)
        yd = y.double()
        m = self.inner
        yi, hi = yd[m], yh[:, m]
        mh = hi.mean(1, keepdim=True)
        my = yi.mean()
        dh = hi - mh
        a = (dh * (yi - my)).mean(1, keepdim=True) / ((dh * dh).mean(1, keepdim=True) + 1e-10)
        b = my - a * mh
        ys = (a * yh + b).to(yhat.dtype)
        return ys, a.squeeze(1).to(yhat.dtype), b.squeeze(1).to(yhat.dtype)

    def consts_vec(self, tok, vals):
        K = max(1, self.config.max_params)
        out = np.zeros(K, dtype=np.float32)
        cid = self.vocab.const_id
        if cid is not None:
            cv = [v for t, v in zip(tok, vals) if t == cid][:K]
            out[:len(cv)] = cv
        return torch.as_tensor(out, device=self.device)

    def pack(self, cands):
        L = self.config.max_len
        tok = np.full((len(cands), L), PAD, dtype=np.int64)
        for i, c in enumerate(cands):
            tok[i, :len(c["tok"])] = c["tok"]
        consts = torch.stack([self.consts_vec(c["tok"], c["vals"]) for c in cands], 0)
        return torch.as_tensor(tok, device=self.device), consts

    @torch.no_grad()
    def rescore(self, cands):
        if not cands:
            return []
        cfg = self.config
        tok, consts = self.pack(cands)
        N = self.Xf.shape[1]
        Ls = cfg.max_len // 2 + 2
        chunk = max(1, int(float(cfg.eval_mem) // (Ls * N)))
        out = []
        for s in range(0, len(cands), chunk):
            t, c = tok[s:s + chunk], consts[s:s + chunk]
            yh_s, a, b = self.affine_full(self.interp(t, self.Xf, c))
            r2, cx, rew = compute_reward(yh_s, self.yf, t, self.ss_tot, cfg.eta)
            nmse = torch.nan_to_num(((yh_s - self.yf) ** 2).sum(1) / self.ss_tot, nan=1e6, posinf=1e6, neginf=1e6)
            for i in range(t.shape[0]):
                d = dict(cands[s + i])
                d.update(nmse=float(nmse[i]), r2=float(r2[i]), reward=float(rew[i]),
                         a=float(a[i]), b=float(b[i]), complexity=len(d["tok"]))
                out.append(d)
        return out

    def to_best(self, c):
        tok = torch.full((self.config.max_len,), PAD, dtype=torch.long, device=self.device)
        tok[:len(c["tok"])] = torch.as_tensor(c["tok"], dtype=torch.long, device=self.device)
        return dict(tok=tok, consts=self.consts_vec(c["tok"], c["vals"]), a=c["a"], b=c["b"], r2=c["r2"], nmse=c["nmse"], complexity=int(c["complexity"]), reward=c["reward"])

    def expr_str(self, tok, consts, a=1.0, b=0.0):
        s = decode(self.vocab, tok.detach().clone(), consts.detach())
        if self.parity != 0:
            pat = "|".join(re.escape(v) for v in self.variables)
            neg = re.sub(r"\b(%s)\b" % pat, r"(-\1)", s)
            s = "((%s) %s (%s))/2" % (s, "+" if self.parity > 0 else "-", neg)
        if self.use_affine:
            if abs(a - 1.0) > 1e-3:
                s = f"{a:.4g} * ({s})"
            if abs(b) > 1e-3:
                s = f"{s} {'+' if b >= 0 else '-'} {abs(b):.4g}"
        return s

    def tid(self, name):
        return self.names.index(name) if name in self.names else None

    def is_const(self, node):
        return self.vocab.const_id is not None and node[0] == self.vocab.const_id and not node[1]

    def nontrivial(self, node):
        toks = unparse(node, [])
        return len(toks) >= 2 and any(t in self.vocab.var_ids for t in toks)

    def make_form(self, form, D, info, tm):
        names, cid = self.names, self.vocab.const_id
        budget = self.config.max_len - len(self.prefix_tok) - self.min_f
        c_left = self.config.max_params - (self.prefix_tok.count(cid) if cid is not None else 0)

        def ok(toks):
            n_c = toks.count(cid) if cid is not None else 0
            return len(toks) <= budget and n_c <= c_left

        (key0, cnt0) = D.most_common(1)[0]
        sg0, nd0 = key0[0], info[key0]
        if form in ("Mul", "Pow"):
            if sg0 < 0 or cnt0 < tm * self.token_ratio:
                return None
            t0, ch = nd0
            if form == "Mul":
                op = self.tid("mul")
                if op is None or names[t0] != "mul":
                    return None
                x, y = ch
                if self.is_const(x) and self.nontrivial(y):
                    A = y
                elif self.is_const(y) and self.nontrivial(x):
                    A = x
                else:
                    return None
            else:
                op = self.tid("pow")
                if op is None or names[t0] != "pow":
                    return None
                x, y = ch
                if not (self.is_const(y) and self.nontrivial(x)):
                    return None
                A = x
            toks = [op] + unparse(A, [])
            return toks if ok(toks) else None

        aid, sid = self.tid("add"), self.tid("sub")
        if aid is None:
            return None
        ranked = [(k, c) for k, c in D.items() if c >= tm * self.token_ratio and self.nontrivial(info[k])]
        ranked.sort(key=lambda kc: (-kc[1], kc[0][1]))
        for n in range(len(ranked), 0, -1):
            sub = [k for k, _ in ranked[:n]]
            pos = [k for k in sub if k[0] > 0]
            neg = [k for k in sub if k[0] < 0 and sid is not None]
            if not pos:
                continue
            cur = unparse(info[pos[0]], [])
            for k in pos[1:]:
                cur = [aid] + cur + unparse(info[k], [])
            for k in neg:
                cur = [sid] + cur + unparse(info[k], [])
            toks = [aid] + cur
            if ok(toks):
                return toks
        return None

    def update_form(self, scored):
        P = len(self.prefix_tok)
        pool = sorted(scored, key=lambda c: c["nmse"])[: self.msdb_n]
        if not pool or pool[0]["nmse"] < 1e-12:
            return
        best = pool[0]["nmse"]
        D, info, tm = Counter(), {}, 0
        for i, c in enumerate(pool):
            if i <= 1 or best / max(c["nmse"], 1e-30) > self.expr_ratio:
                node, _ = parse(c["tok"][P:], self.arity)
                seen = {}
                for sg, nd in flatten_terms(node, self.names):
                    seen.setdefault((sg, canon(nd, self.names)), nd)
                for key, nd in seen.items():
                    D[key] += c.get("count", 1)
                    info.setdefault(key, nd)
                tm += 1
        if not D:
            return
        new = None
        for form in ("Mul", "Pow", "Add"):
            if form in self.forms:
                new = self.make_form(form, D, info, tm)
                if new is not None:
                    break
        if new is None:
            return
        cid = self.vocab.const_id
        new_vals = [random.gauss(0.0, 1.0) if (cid is not None and t == cid) else 0.0 for t in new]
        self.prefix_vals = list(pool[0]["vals"][:P]) + new_vals
        self.prefix_tok = self.prefix_tok + new
        _logger.info("RSRM form -> %s", decode(self.vocab, torch.tensor(self.prefix_tok), None))

    def sample_batch(self, Xt, yt):
        N = yt.numel()
        nb = self.config.fit_batch
        inner = self.inner
        if inner is None or inner.numel() != N:
            inner = torch.ones(N, dtype=torch.bool, device=Xt.device)
        if nb <= 0 or nb >= N:
            return Xt, yt.to(Xt.dtype), inner
        idx = torch.randperm(N, device=Xt.device)[:nb]
        inner_b = inner[idx]
        return Xt[:, idx], yt[idx].to(Xt.dtype), inner_b if int(inner_b.sum()) >= 6 else torch.ones_like(inner_b)

    def run_model(self, model, n, Xt, yt):
        losses, gnorm = [], 0.0
        for _ in range(n):
            out = model(Xt, yt)
            losses.append(float(out[0]))
            if float(out[1]) >= self.stop_r2:
                break
        return float(np.mean(losses)) if losses else 0.0, gnorm

    def refine_constants(self, Xt, yt, max_iter=100):
        bst, cid = self.best, self.vocab.const_id
        if bst is None or cid is None or not bool((bst["tok"] == cid).any()):
            return
        Xt, yt = Xt.to(self.device), yt.to(self.device)
        tok = bst["tok"].unsqueeze(0)
        c = bst["consts"].clone().requires_grad_(True)
        opt = torch.optim.LBFGS([c], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            yh, _, _ = self.affine_full(self.interp(tok, Xt, c), yt)
            loss = ((yh[0] - yt) ** 2).mean() / self.y_var
            loss.backward()
            return loss

        try:
            opt.step(closure)
        except Exception as e:
            _logger.warning("refine_constants failed: %s", e)
            return
        if not bool(torch.isfinite(c).all()):
            return
        with torch.no_grad():
            yh, a_, b_ = self.affine_full(self.interp(tok, Xt, c.detach()), yt)
            r2, _, rew = compute_reward(yh, yt, tok, self.ss_tot, self.config.eta)
            nmse = float(((yh[0] - yt) ** 2).sum() / self.ss_tot)
        if float(r2[0]) >= bst["r2"]:
            bst.update(consts=c.detach().clone(), a=float(a_[0]), b=float(b_[0]), r2=float(r2[0]), nmse=nmse, reward=float(rew[0]))
            self.eqtree = to_expr_str(self.vocab, bst["tok"], bst["consts"], bst["a"], bst["b"])

    def predict(self, Xt):
        with torch.no_grad():
            yh = self.interp(self.best["tok"].unsqueeze(0), Xt, self.best["consts"])[0]
            yh = yh * self.best["a"] + self.best["b"]
        return yh.cpu().numpy()

    def forward(self, Xt, yt):
        if self.config.use_sample_batch:
            Xb, yb, inner_b = self.sample_batch(Xt, yt)
        else:
            Xb, yb, inner_b = Xt, yt, self.inner

        with interpret_patch(self.sym_fn):
            self.rl.set_form(self.prefix_tok, self.prefix_vals, Xb, yb)
            l_rl, g_rl = self.run_model(self.rl, self.rl_rounds, Xb, yb)
            rl_c = collect_candidates(self.rl, self.rl_keep)

            seeds = [(c["tok"], c["vals"]) for c in rl_c[:self.gp.config.population_size // 2]]
            self.gp.set_form(self.prefix_tok, self.prefix_vals, Xb, yb, seeds=seeds)
            l_gp, g_gp = self.run_model(self.gp, self.gp_rounds, Xb, yb)
            gp_c = collect_candidates(self.gp, self.hof_size)

        cnt = Counter(tuple(c["tok"]) for c in rl_c + gp_c)
        uniq = {}
        for c in rl_c + gp_c:
            uniq.setdefault(tuple(c["tok"]), c)
        scored = self.rescore([dict(c, count=cnt[k]) for k, c in uniq.items()])

        if scored:
            cur = max(scored, key=lambda c: c["reward"])
            cur_best = self.to_best(cur)
            cur_eq = to_expr_str(self.vocab, cur_best["tok"], cur_best["consts"], cur_best["a"], cur_best["b"])
            if self.best is None or cur_best["reward"] > self.best["reward"]:
                self.best, self.eqtree = cur_best, cur_eq

        self.update_form(scored)

        self.n_nodes = int(getattr(self.rl, "n_nodes", 0)) + int(getattr(self.gp, "n_nodes", 0))
        best_r2 = float(self.best["r2"]) if self.best is not None else 0.0

        return 0.5 * (l_rl + l_gp), best_r2, self.eqtree


