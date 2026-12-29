from typing import Optional

import torch

from utils.constant_utils import BINARY_FUNCS, UNARY_FUNCS
from utils.utils import name_of


class Vocab:

    def __init__(self, variables, binary, unary, use_const: bool, device):
        self.binary = [name_of(b).lower() for b in binary]
        self.unary = [name_of(u).lower() for u in unary]
        self.variables = [name_of(v) for v in variables]

        for n in self.binary:
            assert n in BINARY_FUNCS, f"unknown binary op: {n}"
        for n in self.unary:
            assert n in UNARY_FUNCS, f"unknown unary op: {n}"

        nb, nu, nv = len(self.binary), len(self.unary), len(self.variables)
        self.names = ["<PAD>", "<EMPTY>"] + self.binary + self.unary + self.variables
        self.bin_ids = list(range(2, 2 + nb))
        self.un_ids = list(range(2 + nb, 2 + nb + nu))
        self.var_ids = list(range(2 + nb + nu, 2 + nb + nu + nv))

        self.const_id: Optional[int] = None
        arity = [0, 0] + [2] * nb + [1] * nu + [0] * nv
        if use_const:
            self.const_id = len(self.names)
            self.names.append("C")
            arity.append(0)

        self.V = len(self.names)
        self.arity = torch.tensor(arity, dtype=torch.long, device=device)          # (V,)
        self.action_ids = torch.arange(2, self.V, dtype=torch.long, device=device)  # (T,) 可写入空位的 token
        self.var_ids_t = torch.tensor(self.var_ids, dtype=torch.long, device=device)
        self.bin_funcs = [BINARY_FUNCS[n] for n in self.binary]
        self.un_funcs = [UNARY_FUNCS[n] for n in self.unary]

