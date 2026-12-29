from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch

from models.gp import GP, Individual
from seq_deal.seq_penalty import SeqPenalty
from seq_deal.seq_scorer import SeqScorer
from utils.utils import PAD, compute_reward, interpret, train_loss, to_expr_str

class DiffGP(GP):
    def __init__(self, args):
        super().__init__(args)
        self.seq_penal = SeqPenalty(vocab=self.vocab)
        self.tau = self.config.tau
        self.fit_w = self.config.fit_weight
        self.node_w = self.config.node_weight
        self.inner = None

    def init_models(self, Xt, yt):
        self.reset()

        self.scorer = SeqScorer(self.vocab.V, self.config.max_len, self.config.d_model, self.config.n_layers, self.config.n_heads).to(self.device)
        self.opt = torch.optim.Adam(self.scorer.parameters(), lr=self.config.lr)

        self.ss_tot = ((yt - yt.mean()) ** 2).sum().clamp(min=1e-12)
        self.y_var = yt.var(unbiased=False).clamp(min=1e-12)
        self.inner = self.init_inner(Xt)
        self.init_population(Xt, yt)

    def init_inner(self, Xt):
        lo = Xt.min(dim=1, keepdim=True).values
        hi = Xt.max(dim=1, keepdim=True).values
        mid = (hi + lo) / 2
        half = ((hi - lo) / 2).clamp(min=1e-12)
        radius = ((Xt - mid).abs() / half).amax(0)
        inner = radius <= radius.median()

        return inner if int(inner.sum()) >= 6 else torch.ones_like(inner)

    def linear_fit(self, yhat, yt, inner=None):
        yh = torch.nan_to_num(yhat.double(), nan=0.0, posinf=1e12, neginf=-1e12)
        y = yt.double()

        m = self.inner if inner is None else inner
        yi, hi = y[m], yh[:, m]
        mh = hi.mean(1, keepdim=True)
        my = yi.mean()
        dh = hi - mh
        a = (dh * (yi - my)).mean(1, keepdim=True) / ((dh * dh).mean(1, keepdim=True) + 1e-10)
        b = my - a * mh

        return (a * yh + b).to(yhat.dtype), a.squeeze(1).to(yhat.dtype), b.squeeze(1).to(yhat.dtype)

    def affine(self, yhat, yt, inner=None):
        if not self.config.affine:
            B = yhat.shape[0]
            return yhat, yhat.new_ones(B), yhat.new_zeros(B)
        return self.linear_fit(yhat, yt, inner)

    def pack_pop(self, inds):
        B, L = len(inds), self.config.max_len
        tok = np.full((B, L), PAD, dtype=np.int64)
        vals = np.zeros((B, L), dtype=np.float32)
        for b, ind in enumerate(inds):
            n = len(ind.tok)
            tok[b, :n] = ind.tok
            vals[b, :n] = ind.vals
        return torch.as_tensor(tok, device=self.device), torch.as_tensor(vals, device=self.device)

    def to_individuals(self, tok, vals):
        tok_np, vals_np = tok.detach().cpu().numpy(), vals.detach().cpu().numpy()
        return [Individual(t[:n].tolist(), v[:n].astype(np.float64).tolist())
                for t, v in zip(tok_np, vals_np) for n in [int((t != PAD).sum())]]

    def consts_from_vals(self, tok, vals):
        B, L = tok.shape
        K = max(1, self.config.max_params)

        cid = self.vocab.const_id
        if cid is None:
            return torch.zeros(B, K, device=tok.device, dtype=torch.float32)

        is_c = tok == cid
        rank = is_c.long().cumsum(1) - 1
        idx = torch.where(is_c & (rank < K), rank, torch.full_like(rank, K))
        out = torch.zeros(B, K + 1, device=tok.device, dtype=torch.float32)
        out.scatter_add_(1, idx, vals.float() * is_c.float())

        return out[:, :K]

    def vals_from_consts(self, tok, consts):
        cid = self.vocab.const_id
        if cid is None:
            return torch.zeros(tok.shape, device=tok.device, dtype=torch.float32)
        is_c = tok == cid
        rank = (is_c.long().cumsum(1) - 1).clamp(0, consts.shape[1] - 1)

        return torch.where(is_c, consts.gather(1, rank), torch.zeros_like(rank, dtype=consts.dtype)).float()

    # ------------------------------------------------------------------ 评估
    def reward_stats(self, yhat_s, tok, yt):
        r2, cx, reward = compute_reward(yhat_s, yt, tok, self.ss_tot, self.config.eta)
        ss_res = ((yhat_s - yt) ** 2).sum(1)
        nmse = torch.nan_to_num(ss_res / self.ss_tot, nan=1e6, posinf=1e6, neginf=1e6)

        return r2, nmse, reward

    @torch.no_grad()
    def score(self, tok, consts, Xt, yt):
        yhat = interpret(self.vocab, tok, self.ops.onehot(tok), Xt, consts)
        yhat_s, a, b = self.affine(yhat, yt)
        r2, nmse, reward = self.reward_stats(yhat_s, tok, yt)

        return r2, nmse, reward, a, b

    def eval_chunk(self, Xt):
        Ls = self.config.max_len // 2 + 2
        return max(1, int(float(self.config.eval_mem) // (Ls * Xt.shape[1])))

    def score_chunked(self, tok, consts, Xt, yt):
        chunk = self.eval_chunk(Xt)
        outs = [self.score(tok[s:s + chunk], consts[s:s + chunk], Xt, yt)
                for s in range(0, tok.shape[0], chunk)]
        return tuple(torch.cat(z, 0) for z in zip(*outs))

    def sample_batch(self, Xt, yt):
        N = yt.numel()
        nb = self.config.fit_batch
        if nb <= 0 or nb >= N:
            return Xt, yt.to(Xt.dtype), self.inner

        idx = torch.randperm(N, device=Xt.device)[:nb]
        inner_b = self.inner[idx]

        return Xt[:, idx], yt[idx].to(Xt.dtype), inner_b if int(inner_b.sum()) >= 6 else torch.ones_like(inner_b)

    def ind_to_best(self, ind, Xt, yt):
        tok = torch.full((self.config.max_len,), PAD, dtype=torch.long, device=self.device)
        tok[:len(ind.tok)] = torch.as_tensor(ind.tok, dtype=torch.long, device=self.device)
        consts = torch.as_tensor(self._consts_vec(ind), device=self.device, dtype=torch.float32)

        with torch.no_grad():
            t1 = tok.unsqueeze(0)
            _, a, b = self.affine(interpret(self.vocab, t1, self.ops.onehot(t1), Xt, consts), yt)
        return dict(tok=tok, consts=consts, a=float(a[0]), b=float(b[0]), r2=float(ind.r2), nmse=float(ind.nmse),
                    complexity=int(ind.complexity), reward=float(ind.fitness), fitness=float(ind.fitness))

    def fit_consts_batch(self, tok, vals, Xt, yt, inner=None):
        vc = self.vocab
        c0 = self.consts_from_vals(tok, vals)

        if vc.const_id is None or self.config.const_fit_steps <= 0 or not bool((tok == vc.const_id).any()):
            return c0

        c = c0.clone().requires_grad_(True)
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

    def pad_row(self, ref):
        return self.ops.onehot(torch.full((), PAD, dtype=torch.long, device=self.device)).to(ref.dtype)

    def encode(self, Y, tok):
        return self.scorer.encode(Y, tok == PAD)

    def node_prior(self, tok):
        return 0.1 + 0.8 * (self.vocab.arity[tok] > 0).float()

    def choose(self, zp, zc, mask, bias=None, bias_w=1.0):
        scores = self.scorer.score(zp, zc)
        if bias is not None:
            scores = self.ops.max_min_norm(scores, mask) + bias_w * self.ops.max_min_norm(bias, mask)
        y, idx, _ = self.ops.gumbel_ste(scores, mask, self.tau)
        return y, idx

    def decide(self, zp, ct, cY, cv, mask, bias=None, bias_w=1.0):
        G, M, L, V = cY.shape
        pad = (ct == PAD) & mask.unsqueeze(-1)

        zc = self.scorer.encode(cY.reshape(G * M, L, V), pad.reshape(G * M, L)).view(G, M, -1)
        y, idx = self.choose(zp, zc, mask, bias, bias_w)
        ar = torch.arange(G, device=ct.device)

        return ct[ar, idx], cv[ar, idx], torch.einsum("gm,gmlv->glv", y, cY)

    def with_stay(self, base, cands, valid, bias=None):
        tok, Y, vals = base
        ct, cY, cv = cands
        ct = torch.cat([tok.unsqueeze(1), ct], 1)
        cY = torch.cat([Y.unsqueeze(1), cY], 1)
        cv = torch.cat([vals.unsqueeze(1), cv], 1)

        mask = torch.cat([~valid.any(1, keepdim=True), valid], 1)
        if bias is not None:
            bias = torch.cat([torch.zeros_like(bias[:, :1]), bias], 1)

        return ct, cY, cv, mask, bias

    def subtree_cands(self, tok, Y, vals):
        B, L = tok.shape
        V = Y.shape[-1]
        size = self.seq_penal.subtree_size(tok)
        ar = torch.arange(L, device=tok.device)
        src = ar.view(L, 1) + ar.view(1, L)
        keep = (ar.view(1, 1, L) < size.unsqueeze(-1)) & (src < L).unsqueeze(0)

        src = src.clamp(max=L - 1).unsqueeze(0).expand(B, L, L)
        cand_tok = torch.where(keep, tok.unsqueeze(1).expand(B, L, L).gather(2, src), PAD)
        cand_vals = torch.where(keep, vals.unsqueeze(1).expand(B, L, L).gather(2, src), 0.0)
        cand_Y = torch.where(keep.unsqueeze(-1),
                             Y.unsqueeze(1).expand(B, L, L, V).gather(2, src.unsqueeze(-1).expand(B, L, L, V)),
                             self.pad_row(Y))
        valid = (tok != PAD) & (ar >= self.protect).unsqueeze(0)

        return cand_tok, cand_Y, cand_vals, valid

    def splice(self, tA, YA, vA, s, e, tB, YB, vB):
        G, L = tA.shape
        V = YA.shape[-1]
        M = s.shape[1]
        dev = tA.device

        lA = (tA != PAD).sum(1, keepdim=True)
        lB = (tB != PAD).sum(1, keepdim=True)
        j = torch.arange(L, device=dev).view(1, 1, L)
        s3, e3, lB3 = s.unsqueeze(-1), e.unsqueeze(-1), lB.unsqueeze(-1)
        right = e3 + (j - s3 - lB3)

        idx = torch.where(j < s3, j.expand(G, M, L),
                          torch.where(j < s3 + lB3, L + j - s3,
                                      torch.where(right < L, right, torch.full_like(right, 2 * L))))

        padt = torch.full((G, 1), PAD, dtype=tA.dtype, device=dev)
        extT = torch.cat([tA, tB, padt], 1)
        extV = torch.cat([vA, vB, vA.new_zeros(G, 1)], 1)
        extY = torch.cat([YA, YB, self.pad_row(YA).view(1, 1, V).expand(G, 1, V)], 1)
        cand_tok = extT.unsqueeze(1).expand(G, M, 2 * L + 1).gather(2, idx)
        cand_vals = extV.unsqueeze(1).expand(G, M, 2 * L + 1).gather(2, idx)
        cand_Y = extY.unsqueeze(1).expand(G, M, 2 * L + 1, V).gather(2, idx.unsqueeze(-1).expand(G, M, L, V))

        return cand_tok, cand_Y, cand_vals, s + lB + (lA - e)

    def legal(self, cand_tok, new_len, base):
        ok = base & (new_len >= 1) & (new_len <= self.config.max_len)
        cid = self.vocab.const_id
        if cid is not None:
            ok = ok & ((cand_tok == cid).sum(-1) <= self.config.max_params)
        return ok

    def replace_point(self, zpar, tp, Yp, vp, sub_tok, sub_Y, sub_vals):
        G, L = tp.shape
        s = torch.arange(L, device=tp.device).view(1, L).expand(G, L)
        ct, cY, cv, new_len = self.splice(tp, Yp, vp, s, s + self.seq_penal.subtree_size(tp), sub_tok, sub_Y, sub_vals)
        valid = self.legal(ct, new_len, tp != PAD) & (s >= self.protect)
        ct, cY, cv, mask, bias = self.with_stay((tp, Yp, vp), (ct, cY, cv), valid, self.node_prior(tp))
        return self.decide(zpar, ct, cY, cv, mask, bias, self.node_w)

    def make_ctx(self, pop):
        tok, vals = self.pack_pop(pop)
        Y = self.ops.onehot(tok)
        fit = torch.tensor([p.fitness for p in pop], device=self.device, dtype=torch.float32)
        rank = fit.argsort().argsort().float() / max(1, len(pop) - 1)
        return SimpleNamespace(tok=tok, vals=vals, Y=Y, z=self.encode(Y, tok), rank=rank)

    def ctx_mean(self, ctx, g):
        return ctx.z.mean(0, keepdim=True).expand(g, -1)

    def pick(self, ctx, zp):
        n, P = zp.shape[0], ctx.tok.shape[0]
        zc = ctx.z.unsqueeze(0).expand(n, P, -1)
        y, idx = self.choose(zp, zc, torch.ones(n, P, dtype=torch.bool, device=self.device),
                             ctx.rank.unsqueeze(0).expand(n, P), self.fit_w)
        return ctx.tok[idx], ctx.vals[idx], torch.einsum("nm,mlv->nlv", y, ctx.Y)

    def op_reproduction(self, ctx, g):
        return self.pick(ctx, self.ctx_mean(ctx, g))

    def op_crossover(self, ctx, g):
        tp, vp, Yp = self.pick(ctx, self.ctx_mean(ctx, g))
        zpar = self.encode(Yp, tp)
        td, vd, Yd = self.pick(ctx, zpar)
        ct, cY, cv, valid = self.subtree_cands(td, Yd, vd)
        st, sv, sY = self.decide(zpar, ct, cY, cv, valid, self.node_prior(td), self.node_w)
        return self.replace_point(zpar, tp, Yp, vp, st, sY, sv)

    def op_subtree_mutation(self, ctx, g):
        tp, vp, Yp = self.pick(ctx, self.ctx_mean(ctx, g))
        zpar = self.encode(Yp, tp)
        rt, rv = self.random_trees(g)
        return self.replace_point(zpar, tp, Yp, vp, rt, self.ops.onehot(rt), rv)

    def op_hoist_mutation(self, ctx, g):
        tp, vp, Yp = self.pick(ctx, self.ctx_mean(ctx, g))
        zpar = self.encode(Yp, tp)
        ct, cY, cv, valid = self.subtree_cands(tp, Yp, vp)
        st, sv, sY = self.decide(zpar, ct, cY, cv, valid, self.node_prior(tp), self.node_w)
        if self.protect == 0:
            return st, sv, sY
        G = tp.shape[0]
        s = torch.full((G, 1), self.protect, dtype=torch.long, device=tp.device)
        ct2, cY2, cv2, _ = self.splice(tp, Yp, vp, s, (tp != PAD).sum(1, keepdim=True), st, sY, sv)
        return ct2[:, 0], cv2[:, 0], cY2[:, 0]

    def op_point_mutation(self, ctx, g):
        vc = self.vocab
        L, V, dev = self.config.max_len, vc.V, self.device
        tp, vp, Yp = self.pick(ctx, self.ctx_mean(ctx, g))
        zpar = self.encode(Yp, tp)

        act = vc.action_ids
        T = act.numel()
        M = L * T
        pos_m = torch.arange(L, device=dev).repeat_interleave(T)
        act_m = act.repeat(L)
        hit = torch.arange(L, device=dev).view(1, 1, L) == pos_m.view(1, M, 1)

        cand_tok = torch.where(hit, act_m.view(1, M, 1), tp.unsqueeze(1))
        cand_Y = torch.where(hit.unsqueeze(-1), self.ops.onehot(act_m).view(1, M, 1, V), Yp.unsqueeze(1))
        if vc.const_id is not None:
            lo, hi = self.config.const_range
            nv = torch.empty(g, 1, 1, device=dev).uniform_(lo, hi) * (act_m == vc.const_id).view(1, M, 1).float()
        else:
            nv = torch.zeros(g, M, 1, device=dev)
        cand_vals = torch.where(hit, nv.expand(g, M, L), vp.unsqueeze(1))

        tok_at = tp.index_select(1, pos_m)
        ok = (tok_at != PAD) & (vc.arity[act_m].view(1, M) == vc.arity[tok_at]) & (act_m.view(1, M) != tok_at)
        ok = ok & (pos_m.view(1, M) >= self.protect)
        if vc.const_id is not None:
            n_c = (tp == vc.const_id).sum(1, keepdim=True)
            ok = ok & ~((act_m == vc.const_id).view(1, M) & (tok_at != vc.const_id) & (n_c >= self.config.max_params))

        ct, cY, cv, mask, _ = self.with_stay((tp, Yp, vp), (cand_tok, cand_Y, cand_vals), ok)
        return self.decide(zpar, ct, cY, cv, mask)

    def random_trees(self, g):
        L = self.config.max_len
        tok = np.full((g, L), PAD, dtype=np.int64)
        vals = np.zeros((g, L), dtype=np.float32)
        for i in range(g):
            t, v = self.random_tree()
            tok[i, :len(t)] = t
            vals[i, :len(v)] = v
        return torch.as_tensor(tok, device=self.device), torch.as_tensor(vals, device=self.device)

    def breed(self, population, n_child):
        fns = {
            "crossover": self.op_crossover,
            "subtree-mutation": self.op_subtree_mutation,
            "hoist-mutation": self.op_hoist_mutation,
            "point-mutation": self.op_point_mutation,
            "reproduction": self.op_reproduction,
        }

        ctx = self.make_ctx(population)
        names = list(self.method_probs.keys())
        cum = np.cumsum(list(self.method_probs.values()))
        mid = np.minimum(np.searchsorted(cum, self.rng.random(n_child)), len(names) - 1)

        toks, valss, Ys = [], [], []
        for k, name in enumerate(names):
            g = int((mid == k).sum())
            if g == 0:
                continue
            t, v, Y = fns[name](ctx, g)
            toks.append(t)
            valss.append(v)
            Ys.append(Y)
        return torch.cat(toks, 0), torch.cat(valss, 0), torch.cat(Ys, 0)

    def predict(self, X):
        yhat = super().predict(X)
        return yhat * self.best.get("a", 1.0) + self.best.get("b", 0.0)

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
            r2, nmse, reward = self.reward_stats(yh, tok, yt)

        if float(r2[0]) >= bst["r2"]:
            bst.update(consts=c.detach().clone(), a=float(a_[0]), b=float(b_[0]), r2=float(r2[0]),
                       nmse=float(nmse[0]), reward=float(reward[0]), fitness=float(reward[0]))
            self.eqtree = to_expr_str(self.vocab, bst["tok"], bst["consts"], bst["a"], bst["b"])

    def forward(self, Xt, yt):
        Xt, yt = Xt.to(self.device), yt.to(self.device)
        if self.population is None:
            self._init_population(Xt, yt)
        pop = self.population

        elites = [p.copy() for p in sorted(pop, key=lambda x: x.fitness, reverse=True)[:self.config.elitism_k]]
        tok, vals, Y = self.breed(pop, self.config.population_size - self.config.elitism_k)

        if self.config.use_sample_batch:
            Xb, yb, inner_b = self.sample_batch(Xt, yt)
        else:
            Xb, yb, inner_b = Xt, yt, self.inner
        consts = self.fit_consts_batch(tok, vals, Xb, yb, inner_b)
        yhat = interpret(self.vocab, tok, Y, Xb, consts)
        yhat_s, _, _ = self.affine(yhat, yb, inner_b)

        loss_b = train_loss(yhat_s, yb, self.y_var)
        if self.config.use_viol_pen:
            loss_b = loss_b + self.config.viol_pen * self.seq_penal.pow_penalty(tok).to(loss_b.dtype)

        k = min(self.config.topk, loss_b.numel())
        loss = torch.topk(loss_b, k, largest=False).values.mean()

        if loss.requires_grad and bool(torch.isfinite(loss)):
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(self.scorer.parameters(), self.config.grad_clip)
            gnorm = float(gn)
            if math.isfinite(gnorm):
                self.opt.step()
        loss_val = loss.detach()

        r2, nmse, reward, _, _ = self.score_chunked(tok, consts, Xt, yt)
        children = self.to_individuals(tok, self.vals_from_consts(tok, consts))
        for ind, r, m, f in zip(children, r2.tolist(), nmse.tolist(), reward.tolist()):
            ind.r2, ind.nmse = float(r), float(m)
            ind.fitness = float(f) if np.isfinite(f) else 0.0
        self.population = elites + children

        cur = max(self.population, key=lambda x: x.fitness)
        cur_best = self.ind_to_best(cur, Xt, yt)
        cur_eqtree = to_expr_str(self.vocab, cur_best["tok"], cur_best["consts"], cur_best["a"], cur_best["b"])
        if self.best is None or cur_best["fitness"] > self.best["fitness"]:
            self.best, self.eqtree = cur_best, cur_eqtree

        best_r2 = float(self.best["r2"]) if self.best is not None else 0.0

        return loss_val, best_r2, self.eqtree



