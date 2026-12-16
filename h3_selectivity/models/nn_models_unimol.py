"""PyTorch encoder for frozen Uni-Mol embeddings plus descriptors; same gated head as nn_models."""
import torch
from torch import nn


class DeepUniMolPhyschemEncoder(nn.Module):
    def __init__(self, bits, phys, d=128, widths=(256, 128), bit_dropout=0.2, phys_hidden=16):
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
