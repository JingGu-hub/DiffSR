import torch

from utils.utils import interpret, PAD


class SeqPenalty:
    def __init__(self, vocab):
        self.vocab = vocab

    def subtree_size(self, tok):
        B, L = tok.shape
        ar = self.vocab.arity[tok]
        size = torch.zeros(B, L + 2, dtype=torch.long, device=tok.device)

        for i in range(L - 1, -1, -1):
            s1 = size[:, i + 1]
            j2 = (i + 1 + s1).clamp(max=L + 1)
            s2 = size.gather(1, j2.unsqueeze(1)).squeeze(1)
            s = 1 + s1 * (ar[:, i] >= 1).long() + s2 * (ar[:, i] == 2).long()
            size[:, i] = s * (tok[:, i] != PAD).long()

        return size[:, :L]

    def pow_penalty(self, tok):
        vc = self.vocab
        B, L = tok.shape
        if "pow" not in vc.binary:
            return torch.zeros(B, dtype=torch.bool, device=tok.device)

        pow_id = vc.bin_ids[vc.binary.index("pow")]
        size = self.subtree_size(tok)
        s1 = torch.cat([size[:, 1:], size.new_zeros(B, 1)], dim=1)
        j = (torch.arange(L, device=tok.device).unsqueeze(0) + 1 + s1).clamp(max=L - 1)
        s2 = size.gather(1, j)

        return ((tok == pow_id) & (s2 > 1)).any(1)
