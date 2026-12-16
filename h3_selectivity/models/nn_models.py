"""PyTorch models: Morgan + descriptor encoder, genotype embedding, and the class-gated potency head."""
import torch
import torch.nn.functional as F
from torch import nn


class MorganPhyschemEncoder(nn.Module):
    """Molecule index -> 32-D z_drug. A GCN encoder later exposes the same (embed_dim, forward)."""
    def __init__(self, bits, phys, embed_dim=32, bit_dropout=0.2, phys_hidden=16):
        super().__init__()
        self.embed_dim = embed_dim
        # Buffers travel with the model but are NOT trained: they are the input store.
        self.register_buffer("bits", bits)     # (N, 2048)
        self.register_buffer("phys", phys)     # (N, 7)
        self.bit_drop = nn.Dropout(bit_dropout)               # dropout only on the bit branch
        self.bit_fc = nn.Linear(bits.shape[1], embed_dim)     # the ~65k-weight layer
        self.phys_fc = nn.Linear(phys.shape[1], phys_hidden)  # scalars get their own branch
        self.out = nn.Sequential(nn.ReLU(), nn.Linear(embed_dim + phys_hidden, embed_dim))

    def forward(self, mol_idx):
        h = torch.cat([self.bit_fc(self.bit_drop(self.bits[mol_idx])),
                       torch.relu(self.phys_fc(self.phys[mol_idx]))], dim=1)
        return self.out(h)


class DeepMorganPhyschemEncoder(nn.Module):
    def __init__(self, bits, phys, d=128, widths=(512, 256), bit_dropout=0.2, phys_hidden=16):
        super().__init__()
        self.embed_dim = d
        self.register_buffer("bits", bits)
        self.register_buffer("phys", phys)
        self.bit_drop = nn.Dropout(bit_dropout)
        self.bit_fc = nn.Linear(bits.shape[1], widths[0])
        self.phys_fc = nn.Linear(phys.shape[1], phys_hidden)
        layers = []
        in_dim = widths[0] + phys_hidden
        for width in widths[1:]:
            layers.extend([nn.Linear(in_dim, width), nn.ReLU()])
            in_dim = width
        layers.append(nn.Linear(in_dim, d))
        self.out = nn.Sequential(*layers)

    def forward(self, mol_idx):
        b = torch.relu(self.bit_fc(self.bit_drop(self.bits[mol_idx])))
        p = torch.relu(self.phys_fc(self.phys[mol_idx]))
        return self.out(torch.cat([b, p], dim=1))


class HierResidual(nn.Module):
    """y = b0 + b_class + f(drug) + <z_drug, e_class + delta_g> + b_assay"""
    def __init__(self, encoder, n_class, n_geno, n_assay=4, y_mean=0.0, e_std = 0.1):
        super().__init__()
        d = encoder.embed_dim
        self.encoder = encoder
        self.e_class = nn.Embedding(n_class, d) #robichaux class
        nn.init.normal_(self.e_class.weight, std=e_std)
        self.delta = nn.Embedding(n_geno, d)       # per-genotype correction, starts at exactly 0
        nn.init.zeros_(self.delta.weight)
        self.f_drug = nn.Linear(d, 1)              # main effect of the drug alone
        self.b_class = nn.Embedding(n_class, 1)
        self.b_assay = nn.Embedding(n_assay, 1)
        nn.init.zeros_(self.b_class.weight)
        nn.init.zeros_(self.b_assay.weight)
        self.b0 = nn.Parameter(torch.tensor(float(y_mean)))   # start at the training mean

    def _branch(self, z_drug, cls, geno, assay):
        z_mut = self.e_class(cls) + self.delta(geno)   # (B, d)
        inter = (z_drug * z_mut).sum(1)                          # interaction of drug and muytation
        return (self.b0 + self.b_class(cls).squeeze(1) + self.f_drug(z_drug).squeeze(1)
                + inter + self.b_assay(assay).squeeze(1)) #what

    def forward(self, b):
        z_drug = self.encoder(b["mol"])                          # (B, d)
        return self._branch(z_drug, b["cls"], b["geno"], b["assay"])

    def predict_delta(self, b_pair):
        z_drug = self.encoder(b_pair["mol"])
        y_mut = self._branch(z_drug, b_pair["mut_cls"], b_pair["mut_geno"], b_pair["mut_assay"])
        y_wt = self._branch(z_drug, b_pair["wt_cls"], b_pair["wt_geno"], b_pair["wt_assay"])
        return y_mut - y_wt

    def penalty(self):
        # L2 on delta: a genotype with little data stays near zero and falls back to its class.
        return self.delta.weight.pow(2).sum()


class GroupedMLP(nn.Module):
    """Step 2 arm: identical network, only the group map (and n_groups) changes."""
    def __init__(self, encoder, n_groups, n_assay=4, group_dim=8, hidden=32, dropout=0.3):
        super().__init__()
        self.encoder, self.n_assay = encoder, n_assay
        self.group_emb = nn.Embedding(n_groups, group_dim)
        nn.init.normal_(self.group_emb.weight, std=0.01)   # unseen groups start near neutral
        self.head = nn.Sequential(nn.Linear(encoder.embed_dim + group_dim + n_assay, hidden),
                                  nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, b):
        a = F.one_hot(b["assay"], self.n_assay).float()
        z = self.encoder(b["mol"])
        return self.head(torch.cat([z, self.group_emb(b["group"]), a], 1)).squeeze(1)


class GatedHeadMLP(nn.Module):
    def __init__(self, encoder, n_gates, n_assay=3, n_geno=0, geno_dim=16, n_tokens=0,
                 n_papers=0, hidden_dim=64, n_hidden=2, dropout=0.15, y_mean=0.0,
                 paper_weight=1.0):
        super().__init__()
        assert n_hidden in {1, 2, 3}, "n_hidden must be 1, 2, or 3"
        self.encoder = encoder
        self.n_assay = n_assay
        self.paper_weight = paper_weight
        self.delta = nn.Embedding(n_geno, geno_dim) if n_geno > 0 else None
        if self.delta is not None:
            nn.init.zeros_(self.delta.weight)
        self.token_fc = nn.Linear(n_tokens, geno_dim, bias=False) if n_tokens > 0 else None
        self.paper = nn.Embedding(n_papers + 1, 1, padding_idx=0) if n_papers > 0 else None
        if self.paper is not None:
            nn.init.zeros_(self.paper.weight)
        rep_dim = geno_dim if (self.delta is not None or self.token_fc is not None) else 0
        widths = [hidden_dim, hidden_dim // 2, hidden_dim // 4][:n_hidden]
        layers, in_dim = [], encoder.embed_dim + n_assay + rep_dim
        for width in widths:
            layers.extend([nn.Linear(in_dim, width), nn.ReLU(), nn.Dropout(dropout)])
            in_dim = width
        self.mlp = nn.Sequential(*layers)
        self.readout = nn.Linear(in_dim, n_gates)
        nn.init.constant_(self.readout.bias, float(y_mean))

    def _representation(self, geno, tokens):
        parts = []
        if self.delta is not None:
            parts.append(self.delta(geno))
        if self.token_fc is not None:
            parts.append(self.token_fc(tokens))
        if not parts:
            return None
        out = parts[0]
        for part in parts[1:]:
            out = out + part
        return out

    def forward_gate(self, z, gate, geno, tokens, assay):
        assay_oh = F.one_hot(assay, self.n_assay).float()
        rep = self._representation(geno, tokens)
        x = torch.cat([z, assay_oh] + ([] if rep is None else [rep]), dim=1)
        heads = self.readout(self.mlp(x))
        return heads.gather(1, gate.view(-1, 1)).squeeze(1)

    def forward(self, b):
        z = self.encoder(b["mol"])
        out = self.forward_gate(z, b["gate"], b["geno"], b["tokens"], b["assay"])
        if self.paper is not None:
            out = out + self.paper(b["paper"]).squeeze(1)
        return out

    def predict_delta(self, b_pair):
        z = self.encoder(b_pair["mol"])
        y_mut = self.forward_gate(z, b_pair["mut_gate"], b_pair["mut_geno"],
                                  b_pair["mut_tokens"], b_pair["mut_assay"])
        y_wt = self.forward_gate(z, b_pair["wt_gate"], b_pair["wt_geno"],
                                 b_pair["wt_tokens"], b_pair["wt_assay"])
        return y_mut - y_wt

    def penalty(self):
        total = torch.tensor(0.0, device=self.readout.weight.device)
        if self.delta is not None:
            total = total + self.delta.weight.pow(2).sum()
        if self.paper is not None:
            total = total + self.paper_weight * self.paper.weight.pow(2).sum()
        return total

def init_weights(model, scheme="default"):
    if scheme != "he":
        return                      # "default" keeps PyTorch's own initialization
    for m in model.modules():       # walks the model and every layer inside it, encoder included
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)
