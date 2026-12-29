# -*- coding: utf-8 -*-
"""基础工具 + 全局常量。"""
from __future__ import annotations

import datetime
import math
import os
import random
from typing import Optional

import numpy as np
import scipy as sp
import torch

import torch.nn.functional as F

from utils.constant_utils import CLIP, DIV_EPS, PAD, EMPTY, PREC_DIGITS

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def clip(x: torch.Tensor, clip=CLIP, USE_CLIP=True) -> torch.Tensor:
    if not USE_CLIP:
        return x
    return torch.nan_to_num(x, nan=0.0, posinf=clip, neginf=-clip).clamp(-clip, clip)


def name_of(x) -> str:
    if isinstance(x, str):
        return x
    if isinstance(x, type):
        return x.__name__
    if hasattr(x, "name"):
        return str(x.name)
    return getattr(x, "__name__", str(x))

def prepare_X(X, variables, device="cpu") -> torch.Tensor:
    d = len(variables)
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.shape[1] != d and arr.shape[0] == d:  # 兼容 (n_dims, n_samples)
        arr = arr.T

    cols = [arr[:, i] for i in range(d)]

    return torch.tensor(np.stack(cols, 0), dtype=torch.float32, device=device)

def init_data(args, X, y, variables):
    Xt = prepare_X(X, variables, args.device)
    yt = torch.as_tensor(np.asarray(y, dtype=np.float64).reshape(-1)).to(args.device)

    return Xt, yt

def center(h, Yg, use_center=True):
    hd = h.detach()
    return h - Yg.sum(-1, keepdim=True) * hd + hd


def interpret(vocab, tok, Y, Xt, consts):
    vc = vocab
    B, L = tok.shape
    N = Xt.shape[1]
    dt = Xt.dtype
    arity = vc.arity[tok]
    not_pad = tok != PAD

    if vc.const_id is not None:
        rank = ((tok == vc.const_id).long().cumsum(1) - 1).clamp(0, consts.shape[-1] - 1)
        cval = consts[rank] if consts.dim() == 1 else torch.gather(consts, 1, rank)
        leaf_ids = list(vc.var_ids) + [vc.const_id]
    else:
        cval = torch.zeros(B, L, dtype=dt, device=Xt.device)
        leaf_ids = list(vc.var_ids)

    Ls = L // 2 + 2
    S = torch.zeros(B, Ls, N, dtype=dt, device=Xt.device)
    ptr = torch.zeros(B, dtype=torch.long, device=Xt.device)
    rows = torch.arange(B, device=Xt.device)
    active_cols = not_pad.any(0).tolist()

    for i in range(L - 1, -1, -1):
        if not active_cols[i]:
            continue
        act, ar = not_pad[:, i], arity[:, i]
        a = S[rows, (ptr - 1).clamp(min=0)]
        b = S[rows, (ptr - 2).clamp(min=0)]
        Yi = Y[:, i]

        h0 = Yi[:, vc.var_ids_t] @ Xt
        if vc.const_id is not None:
            h0 = h0 + Yi[:, vc.const_id].unsqueeze(-1) * cval[:, i].unsqueeze(-1)
        h0 = center(h0, Yi[:, leaf_ids])

        h1 = torch.zeros_like(a)
        for tid, f in zip(vc.un_ids, vc.un_funcs):
            h1 = h1 + Yi[:, tid].unsqueeze(-1) * clip(f(a))
        if vc.un_ids:
            h1 = center(h1, Yi[:, vc.un_ids])

        h2 = torch.zeros_like(a)
        for tid, f in zip(vc.bin_ids, vc.bin_funcs):
            h2 = h2 + Yi[:, tid].unsqueeze(-1) * clip(f(a, b))
        if vc.bin_ids:
            h2 = center(h2, Yi[:, vc.bin_ids])

        v = torch.where((ar == 0).unsqueeze(-1), h0, torch.where((ar == 1).unsqueeze(-1), h1, h2))

        wpos = (ptr - ar).clamp(0, Ls - 1)
        oh = F.one_hot(wpos, Ls).to(dt) * act.unsqueeze(-1).to(dt)
        S = S * (1.0 - oh).unsqueeze(-1) + oh.unsqueeze(-1) * v.unsqueeze(1)
        ptr = torch.where(act, ptr - ar + 1, ptr)

    return S[:, 0]



def decode(vocab, tok: torch.Tensor, consts=None):
    t = tok.tolist()
    pos, cc = [0], [0]

    def rec() -> str:
        if pos[0] >= len(t):
            return "□"
        x = t[pos[0]]
        pos[0] += 1
        if x in (PAD, EMPTY):
            return "□"
        nm, k = vocab.names[x], int(vocab.arity[x])
        if vocab.const_id is not None and x == vocab.const_id:
            if consts is None:
                cc[0] += 1
                return "C"
            r = min(cc[0], consts.numel() - 1)
            cc[0] += 1
            return f"{float(consts[r]):.4g}"
        if k == 0:
            return nm
        args = [rec() for _ in range(k)]
        if k == 2:
            sym = {"add": "+", "sub": "-", "mul": "*", "div": "/"}.get(nm)
            return f"({args[0]} {sym} {args[1]})" if sym else f"{nm}({args[0]}, {args[1]})"
        if nm == "neg":
            return f"(-{args[0]})"
        if nm == "inv":
            return f"(1/{args[0]})"
        return f"{nm}({args[0]})"

    return rec()

def compute_reward(yhat_d, y, tok, ss_tot, eta):
    ss_res = ((yhat_d - y) ** 2).sum(1)
    nmse = torch.nan_to_num(ss_res / ss_tot, nan=1e6, posinf=1e6, neginf=1e6)
    r2 = (1.0 - nmse).clamp(0.0, 1.0)
    cx = (tok != PAD).sum(1).to(yhat_d.dtype)

    coarse = ((1.0 - nmse) / (1.0 + nmse)).clamp(min=0.0)
    fine = (-torch.log10(nmse.clamp(min=1e-12)) / PREC_DIGITS).clamp(0.0, 1.0)
    reward = (eta ** cx) * (0.5 * coarse + 0.5 * fine)

    return r2, cx, torch.nan_to_num(reward, nan=0.0, posinf=0.0, neginf=0.0)

def train_loss(yhat, y, y_var, floor=1e-8):
    err = (yhat - y) ** 2 / y_var
    err = torch.nan_to_num(err, nan=1e4, posinf=1e4, neginf=1e4).clamp(max=1e4)
    loss = torch.log(err.mean(1) + floor)

    return loss

def to_expr_str(vocab, tok, consts, a=1.0, b=0.0):
    s = decode(vocab, tok.detach().clone(), consts)
    if abs(a - 1.0) > 1e-3:
        s = f"{a:.4g} * ({s})"
    if abs(b) > 1e-3:
        s = f"{s} {'+' if b >= 0 else '-'} {abs(b):.4g}"
    return s

def evaluate_model(model, X, y):
    y_np = y.cpu().numpy() if isinstance(y, torch.Tensor) else np.asarray(y, dtype=np.float64)
    p = np.asarray(model.predict(X), dtype=np.float64)
    p = np.nan_to_num(p, nan=0.0, posinf=1e6, neginf=-1e6)

    ss_res = float(((y_np - p) ** 2).sum())
    ss_tot = max(float(((y_np - y_np.mean()) ** 2).sum()), 1e-12)

    nmse = ss_res / ss_tot
    r2 = 1.0 - nmse
    acc01 = float(np.mean(np.abs(y_np - p) <= 0.1))

    rec = getattr(model, "best", None)

    return r2, acc01

