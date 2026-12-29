import torch

from models.dgp import DiffGP
from models.dmcts import DiffMCTS, Node
from models.rsrm import RSRM, aligned_vals
from utils.utils import EMPTY, PAD


class FormDMCTS(DiffMCTS):
    def __init__(self, args):
        super().__init__(args)
        self.prefix_tok = []
        self.prefix_vals = []
        self.hof = {}
        self.hof_size = int(getattr(args, "rsrm_rl_keep", 250))

    def init_tree(self):
        L = self.config.max_len
        root_tok = torch.full((L,), PAD, dtype=torch.long, device=self.device)
        P = len(self.prefix_tok)
        if P:
            root_tok[:P] = torch.tensor(self.prefix_tok, dtype=torch.long, device=self.device)
        root_tok[P] = EMPTY
        self.root = Node(root_tok)
        self.n_nodes = 1

    def set_form(self, prefix_tok, prefix_vals, Xt, yt):
        self.prefix_tok = [int(t) for t in prefix_tok]
        self.prefix_vals = [float(v) for v in prefix_vals]
        self.init_tree()
        self.best, self.eqtree, self.hof = None, None, {}
        cid = self.vocab.const_id
        if cid is not None:
            cv = [v for t, v in zip(self.prefix_tok, self.prefix_vals) if t == cid][: self.consts.numel()]
            if cv:
                with torch.no_grad():
                    self.consts.data[: len(cv)] = torch.tensor(cv, device=self.device, dtype=self.consts.dtype)

    def reward(self, tok, Y, consts, yhat, Xt, yt):
        r2, cx, reward = super().reward(tok, Y, consts, yhat, Xt, yt)
        nmse = torch.nan_to_num(((yhat - yt) ** 2).sum(1) / self.ss_tot, nan=1e6, posinf=1e6, neginf=1e6)
        k = min(16, reward.numel())
        for i in torch.topk(reward, k).indices.tolist():
            t = [int(x) for x in tok[i].tolist() if x != PAD]
            key = tuple(t)
            old = self.hof.get(key)
            if old is None or float(reward[i]) > old["reward"]:
                self.hof[key] = dict(tok=t, vals=aligned_vals(self.vocab, t, consts[i].detach().cpu().tolist()), nmse=float(nmse[i]), reward=float(reward[i]))

        if len(self.hof) > 4 * self.hof_size:
            keep = sorted(self.hof.items(), key=lambda kv: -kv[1]["reward"])[: 2 * self.hof_size]
            self.hof = dict(keep)

        return r2, cx, reward

    def candidates(self, k):
        return sorted(self.hof.values(), key=lambda c: -c["reward"])[:k]

class DiffRSRM(RSRM):
    DIFFERENTIABLE = True

    def _build_searchers(self):
        return FormDMCTS(self.config), DiffGP(self._gp_args())


