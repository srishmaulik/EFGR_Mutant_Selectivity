"""Second-round H1 search over Morgan and Uni-Mol recipes; its helpers are reused by later scripts."""
import argparse
import ast
import csv
import json
import math
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch import nn

from . import config as cfg, data_h1, features, features_unimol, groupings, nn_data_h1, nn_models, train
from .nn_models_unimol import DeepUniMolPhyschemEncoder
from .tune_h1_report import jaggedness, mean_se, regime


PYTHON = Path(sys.executable)  # the interpreter you launched this script with (was a hard-coded personal path)
OUT_CSV = cfg.OUT_DIR / "h1_embeddings" / "h1_search_v2.csv"
UNIMOL_NPZ = cfg.OUT_DIR / "h1_embeddings" / "unimol" / "unimol_cls_safe.npz"
UNIMOL_SHA = "6ad2d40a83c4dc8d34f843fead65b854027162881e37af9cc0c2cb217c20b37c"
SEARCH_SEEDS = [0, 1, 2]
FRESH_SEEDS = [3, 4, 5, 6, 7]

REFERENCE = {
    "widths": (256, 128), "d": 128, "input_dropout": 0.2, "phys_hidden": 16,
    "hidden_dim": 64, "n_hidden": 2, "head_dropout": 0.15, "activation": "relu",
    "normalization": "none", "init": "default", "optimizer": "adamw", "lr": 1e-3,
    "scheduler": "none", "warmup": 0, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8,
    "amsgrad": False, "encoder_wd": 1e-4, "head_wd": 0.0, "batch": 64,
    "patience": 30, "max_epochs": 300, "grad_clip": None, "loss": "mse",
    "huber_delta": None, "lam": 0.0, "geno_dim": 16, "paper_offset": False,
    "paper_weight": 1.0, "physchem_clip": 4.0, "embedding_scaling": "zscore",
    "target_standardize": False,
}

CSV_COLUMNS = [
    "run_id", "track", "step", "family", "parent_run", "changed_param", "old_value",
    "new_value", "trigger", "decision", "seeds", "encoder", "widths", "d",
    "input_dropout", "phys_hidden", "hidden_dim", "n_hidden", "head_dropout",
    "activation", "normalization", "init", "optimizer", "lr", "scheduler", "warmup",
    "beta1", "beta2", "eps", "amsgrad", "encoder_wd", "head_wd", "batch",
    "patience", "max_epochs", "grad_clip", "loss", "huber_delta", "lam", "geno_dim",
    "paper_offset", "paper_weight", "physchem_clip", "embedding_scaling", "target_standardize",
    "val_mae_mean", "val_mae_se", "val_mae_per_seed", "val_mse", "val_rmse",
    "val_pearson", "val_spearman", "val_bias", "pred_sd_ratio", "train_mae_eval",
    "train_mse_eval", "r", "J", "best_epoch_mean", "early_stop_epoch_mean",
    "out_share", "mae_classical_like", "mae_3S", "mae_3R", "mae_PACC", "mae_WT",
    "pearson_classical_like", "pearson_3S", "pearson_3R", "pearson_PACC", "pearson_WT",
    "unseen_compound_mae", "seeds_better_than_parent", "wall_seconds", "boot_mean_diff",
    "boot_lo", "boot_hi", "ens_val_mae", "ens_val_mse", "calib_slope",
]

PARITY = {
    "morgan": [0.8405902457094478, 0.8300847957234183, 0.82377204423893],
    "unimol": [0.8367636177592173, 0.8484932774317241, 0.8430724155879068],
}

CLASS_TO_COL = {
    "Classical-Like": "classical_like",
    "T790M-like-3S": "3S",
    "T790M-like-3R": "3R",
    "PACC": "PACC",
    "WT": "WT",
}


def require_python():
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise RuntimeError(f"wrong interpreter: {sys.executable}; expected {PYTHON}")


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def csv_value(v):
    if isinstance(v, tuple):
        return json.dumps(list(v))
    if isinstance(v, (list, dict)):
        return json.dumps(v)
    if v is None:
        return ""
    return v


def parse_bool(v):
    if isinstance(v, bool):
        return v
    return str(v).lower() == "true"


def parse_value(name, val):
    if val is None:
        return None
    if name == "widths" and isinstance(val, tuple):
        return val
    if name == "widths" and isinstance(val, list):
        return tuple(val)
    if isinstance(val, (bool, int, float)):
        return val
    if val == "":
        return None
    if name == "widths":
        return tuple(json.loads(val))
    if name in {"paper_offset", "target_standardize", "amsgrad"}:
        return parse_bool(val)
    if name in {"d", "phys_hidden", "hidden_dim", "n_hidden", "batch", "patience", "max_epochs", "warmup", "geno_dim"}:
        return int(float(val))
    if name in {"input_dropout", "head_dropout", "lr", "beta1", "beta2", "eps", "encoder_wd", "head_wd", "huber_delta", "lam", "paper_weight", "physchem_clip"}:
        return float(val)
    return val


def stringify_seeds(seeds):
    return ",".join(str(int(s)) for s in seeds)


def activation_module(name):
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    raise ValueError(name)


def activation_fn(name, x):
    if name == "relu":
        return torch.relu(x)
    if name == "gelu":
        return F.gelu(x)
    if name == "silu":
        return F.silu(x)
    raise ValueError(name)


def norm_module(kind, dim):
    if kind in {"layernorm_encoder", "layernorm_head"}:
        return nn.LayerNorm(dim)
    if kind in {"batchnorm_head", "batchnorm_encoder"}:
        return nn.BatchNorm1d(dim)
    return nn.Identity()


class FlexibleEncoder(nn.Module):
    def __init__(self, bits, phys, d, widths, input_dropout, phys_hidden, activation, normalization):
        super().__init__()
        self.embed_dim = d
        self.activation = activation
        self.norm_on = normalization in {"layernorm_encoder", "batchnorm_encoder"}
        self.register_buffer("bits", bits)
        self.register_buffer("phys", phys)
        self.bit_drop = nn.Dropout(input_dropout)
        self.bit_fc = nn.Linear(bits.shape[1], widths[0])
        self.bit_norm = norm_module(normalization, widths[0]) if self.norm_on else nn.Identity()
        self.phys_fc = nn.Linear(phys.shape[1], phys_hidden)
        self.phys_norm = norm_module(normalization, phys_hidden) if self.norm_on else nn.Identity()
        layers = []
        in_dim = widths[0] + phys_hidden
        for width in widths[1:]:
            layers.append(nn.Linear(in_dim, width))
            if self.norm_on:
                layers.append(norm_module(normalization, width))
            layers.append(activation_module(activation))
            in_dim = width
        layers.append(nn.Linear(in_dim, d))
        self.out = nn.Sequential(*layers)

    def forward(self, mol_idx):
        b = activation_fn(self.activation, self.bit_norm(self.bit_fc(self.bit_drop(self.bits[mol_idx]))))
        p = activation_fn(self.activation, self.phys_norm(self.phys_fc(self.phys[mol_idx])))
        return self.out(torch.cat([b, p], dim=1))


class FlexibleHead(nn.Module):
    def __init__(self, encoder, n_gates, n_assay, n_geno, geno_dim, n_papers, hidden_dim, n_hidden,
                 dropout, y_mean, paper_weight, activation, normalization):
        super().__init__()
        assert n_hidden in {1, 2, 3}
        self.encoder = encoder
        self.n_assay = n_assay
        self.paper_weight = paper_weight
        self.activation = activation
        self.norm_on = normalization in {"layernorm_head", "batchnorm_head"}
        self.delta = nn.Embedding(n_geno, geno_dim)
        nn.init.zeros_(self.delta.weight)
        self.paper = nn.Embedding(n_papers + 1, 1, padding_idx=0) if n_papers > 0 else None
        if self.paper is not None:
            nn.init.zeros_(self.paper.weight)
        widths = [hidden_dim, hidden_dim // 2, hidden_dim // 4][:n_hidden]
        layers = []
        in_dim = encoder.embed_dim + n_assay + geno_dim
        for width in widths:
            layers.append(nn.Linear(in_dim, width))
            if self.norm_on:
                layers.append(norm_module(normalization, width))
            layers.append(activation_module(activation))
            layers.append(nn.Dropout(dropout))
            in_dim = width
        self.mlp = nn.Sequential(*layers)
        self.readout = nn.Linear(in_dim, n_gates)
        nn.init.constant_(self.readout.bias, float(y_mean))

    def forward_gate(self, z, gate, geno, assay):
        assay_oh = F.one_hot(assay, self.n_assay).float()
        x = torch.cat([z, assay_oh, self.delta(geno)], dim=1)
        heads = self.readout(self.mlp(x))
        return heads.gather(1, gate.view(-1, 1)).squeeze(1)

    def forward(self, b):
        z = self.encoder(b["mol"])
        out = self.forward_gate(z, b["gate"], b["geno"], b["assay"])
        if self.paper is not None:
            out = out + self.paper(b["paper"]).squeeze(1)
        return out

    def penalty(self):
        total = self.delta.weight.pow(2).sum()
        if self.paper is not None:
            total = total + self.paper_weight * self.paper.weight.pow(2).sum()
        return total


def is_default_model_path(c):
    return c["activation"] == "relu" and c["normalization"] == "none"


def fit_phys_scaler(feats, train_ik14, clip):
    rows = [feats.index[k] for k in sorted(set(train_ik14))]
    x = feats.phys_raw[rows]
    std = x.std(axis=0)
    return {"cols": cfg.PHYSCHEM_COLS, "mean": x.mean(axis=0), "std": np.where(std > 0, std, 1.0),
            "clip": float(clip), "n_train_compounds": len(rows)}


def apply_embedding_scaling(raw, feats, train_ik14, scaling):
    if scaling == "zscore":
        scaler = features_unimol.fit_scaler(feats, raw, train_ik14)
        return features_unimol.apply_scaler(raw, scaler)
    if scaling == "none":
        return raw.astype(np.float32)
    if scaling == "l2norm":
        norm = np.linalg.norm(raw, axis=1, keepdims=True)
        return (raw / np.where(norm > 0, norm, 1.0)).astype(np.float32)
    raise ValueError(scaling)


def load_train_val():
    h1 = data_h1.load()
    rows = h1.rows[h1.rows["split"].isin(["train", "val"])].reset_index(drop=True)
    assert not rows["split"].eq("test").any(), "test rows entered train/val context"
    train_df = rows[rows["split"].eq("train")].reset_index(drop=True)
    val_df = rows[rows["split"].eq("val")].reset_index(drop=True)
    assert len(train_df) == 6670, len(train_df)
    assert len(val_df) == 1002, len(val_df)
    return train_df, val_df


def compound_union(train_df, val_df):
    cols = ["resolved_compound_id", "ik14", "smiles"]
    return pd.concat([train_df[cols], val_df[cols]], ignore_index=True).drop_duplicates()


def prepare_base():
    assert UNIMOL_NPZ.exists(), UNIMOL_NPZ
    assert sha256_file(UNIMOL_NPZ) == UNIMOL_SHA
    train_df, val_df = load_train_val()
    feats = features.featurize(compound_union(train_df, val_df))
    assert len(feats.ids) == 4016, len(feats.ids)
    raw_u = features_unimol.align_embeddings(feats, UNIMOL_NPZ)
    assert raw_u.shape == (4016, 512), raw_u.shape
    assert np.isfinite(raw_u).all()
    print(f"G1 train={len(train_df)} val={len(val_df)} unique_ik14={len(feats.ids)}", flush=True)
    return {"train_df": train_df, "val_df": val_df, "feats": feats, "raw_unimol": raw_u}


def materialize_features(base, c):
    feats = base["feats"]
    phys_scaler = fit_phys_scaler(feats, base["train_df"]["ik14"], c["physchem_clip"])
    morgan_bits = torch.tensor(feats.bits, dtype=torch.float32)
    phys = torch.tensor(features.apply_scaler(feats.phys_raw, phys_scaler), dtype=torch.float32)
    unimol = torch.tensor(apply_embedding_scaling(base["raw_unimol"], feats, base["train_df"]["ik14"], c["embedding_scaling"]), dtype=torch.float32)
    assert torch.isfinite(morgan_bits).all() and torch.isfinite(phys).all() and torch.isfinite(unimol).all()
    return {"morgan": morgan_bits, "unimol": unimol}, phys


def maps_and_tensors(base, c):
    train_df, val_df, feats = base["train_df"], base["val_df"], base["feats"]
    map_df = pd.concat([train_df, val_df], ignore_index=True)
    group_map, n_gates = groupings.make_grouping("class", map_df, seed=0, col="genotype_label")
    geno_map, n_geno = groupings.make_grouping("singleton", map_df, col="genotype_label")
    token_map = groupings.token_map(map_df, col="genotype_label")
    paper_map = nn_data_h1.build_paper_map(train_df) if c["paper_offset"] else {}
    tensors = {
        "train": nn_data_h1.split_tensors_h1(train_df, feats, group_map, geno_map, token_map, paper_map),
        "val": nn_data_h1.split_tensors_h1(val_df, feats, group_map, geno_map, token_map, paper_map),
    }
    if not c["paper_offset"]:
        tensors["train"]["paper"] = torch.zeros(len(train_df), dtype=torch.long)
        tensors["val"]["paper"] = torch.zeros(len(val_df), dtype=torch.long)
    assert tensors["val"]["paper"].eq(0).all()
    return n_gates, n_geno, len(paper_map), tensors


def apply_init(model, init, y_mean):
    if init == "default":
        if hasattr(model, "readout"):
            nn.init.constant_(model.readout.bias, float(y_mean))
        return
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name != "readout":
            if init == "he_normal":
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            elif init == "he_uniform":
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
            elif init == "xavier_uniform":
                nn.init.xavier_uniform_(module.weight)
            else:
                raise ValueError(init)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    nn.init.constant_(model.readout.bias, float(y_mean))
    assert torch.allclose(model.readout.bias, torch.full_like(model.readout.bias, float(y_mean)))


def build_model(bits, phys, c, n_gates, n_geno, n_papers, y_mean):
    train.set_seed(c["seed"])
    widths = tuple(c["widths"])
    if is_default_model_path(c):
        if c["encoder"] == "morgan":
            enc = nn_models.DeepMorganPhyschemEncoder(bits[c["encoder"]], phys, d=c["d"], widths=widths,
                                                      bit_dropout=c["input_dropout"], phys_hidden=c["phys_hidden"])
        else:
            enc = DeepUniMolPhyschemEncoder(bits[c["encoder"]], phys, d=c["d"], widths=widths,
                                            bit_dropout=c["input_dropout"], phys_hidden=c["phys_hidden"])
        model = nn_models.GatedHeadMLP(enc, n_gates=n_gates, n_assay=len(cfg.H1_FORMATS), n_geno=n_geno,
                                      geno_dim=c["geno_dim"], n_tokens=0,
                                      n_papers=n_papers if c["paper_offset"] else 0,
                                      hidden_dim=c["hidden_dim"], n_hidden=c["n_hidden"],
                                      dropout=c["head_dropout"], y_mean=y_mean,
                                      paper_weight=c["paper_weight"])
    else:
        enc = FlexibleEncoder(bits[c["encoder"]], phys, c["d"], widths, c["input_dropout"], c["phys_hidden"],
                              c["activation"], c["normalization"])
        model = FlexibleHead(enc, n_gates, len(cfg.H1_FORMATS), n_geno, c["geno_dim"],
                             n_papers if c["paper_offset"] else 0, c["hidden_dim"], c["n_hidden"],
                             c["head_dropout"], y_mean, c["paper_weight"], c["activation"], c["normalization"])
    apply_init(model, c["init"], y_mean)
    return model


def optimizer_for(model, c):
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    groups = [{"params": enc, "weight_decay": c["encoder_wd"]}, {"params": rest, "weight_decay": c["head_wd"]}]
    if c["optimizer"] == "adamw":
        return torch.optim.AdamW(groups, lr=c["lr"], betas=(c["beta1"], c["beta2"]), eps=c["eps"], amsgrad=c["amsgrad"])
    if c["optimizer"] == "adam":
        return torch.optim.Adam(groups, lr=c["lr"], betas=(c["beta1"], c["beta2"]), eps=c["eps"], amsgrad=c["amsgrad"])
    raise ValueError(c["optimizer"])


def scheduler_for(opt, c):
    if c["scheduler"] == "none":
        return None
    if c["scheduler"] == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=8)
    if c["scheduler"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=c["max_epochs"], eta_min=0.0)
    if c["scheduler"] == "warmup5":
        return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda e: min(1.0, float(e + 1) / 5.0))
    raise ValueError(c["scheduler"])


def metric_block(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = pred - y
    pear = np.nan if np.ptp(y) == 0 or np.ptp(pred) == 0 else float(np.corrcoef(y, pred)[0, 1])
    spear = np.nan if np.ptp(y) == 0 or np.ptp(pred) == 0 else float(spearmanr(y, pred)[0])
    return {"mae": float(np.abs(err).mean()), "mse": float(np.mean(err * err)),
            "rmse": float(np.sqrt(np.mean(err * err))), "pearson": pear,
            "spearman": spear, "bias": float(err.mean())}


def predict(model, tensors, c, y_mean, y_std):
    model.eval()
    with torch.no_grad():
        pred = model(tensors)
    assert torch.isfinite(pred).all(), "non-finite prediction"
    arr = pred.detach().numpy()
    if c["target_standardize"]:
        arr = arr * y_std + y_mean
    return arr


def loss_value(model_pred, y_orig, c, y_mean, y_std):
    y = (y_orig - y_mean) / y_std if c["target_standardize"] else y_orig
    if c["loss"] == "mse":
        return F.mse_loss(model_pred, y)
    if c["loss"] == "huber":
        return F.huber_loss(model_pred, y, delta=float(c["huber_delta"]))
    raise ValueError(c["loss"])


def fit_seed(base, config, seed):
    c = deepcopy(config)
    c["seed"] = seed
    bits, phys = materialize_features(base, c)
    n_gates, n_geno, n_papers, tensors = maps_and_tensors(base, c)
    y_train = tensors["train"]["y"]
    y_mean_orig = float(y_train.mean())
    y_std = float(y_train.std(unbiased=False)) if c["target_standardize"] else 1.0
    y_mean_model = 0.0 if c["target_standardize"] else y_mean_orig
    model = build_model(bits, phys, c, n_gates, n_geno, n_papers, y_mean_model)
    opt = optimizer_for(model, c)
    sched = scheduler_for(opt, c)
    g = torch.Generator().manual_seed(seed)
    tr = tensors["train"]
    best = {"mae": float("inf"), "state": None, "epoch": -1}
    rows = []
    bad = 0
    start = time.time()
    for epoch in range(c["max_epochs"]):
        model.train()
        perm = torch.randperm(len(tr["y"]), generator=g)
        for i in range(0, len(perm), c["batch"]):
            b = {k: v[perm[i:i + c["batch"]]] for k, v in tr.items()}
            raw_pred = model(b)
            loss = loss_value(raw_pred, b["y"], c, y_mean_orig, y_std)
            if c["lam"] > 0 and hasattr(model, "penalty"):
                loss = loss + c["lam"] * model.penalty()
            assert torch.isfinite(loss), "non-finite loss"
            opt.zero_grad()
            loss.backward()
            if c["grad_clip"] is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"])
            opt.step()
        tr_pred = predict(model, tensors["train"], c, y_mean_orig, y_std)
        va_pred = predict(model, tensors["val"], c, y_mean_orig, y_std)
        tr_m = metric_block(tensors["train"]["y"].numpy(), tr_pred)
        va_m = metric_block(tensors["val"]["y"].numpy(), va_pred)
        rows.append({"epoch": epoch, "val_mae": va_m["mae"]})
        if sched is not None:
            if c["scheduler"] == "plateau":
                sched.step(va_m["mae"])
            else:
                sched.step()
        if va_m["mae"] < best["mae"] - 1e-4:
            best = {"mae": va_m["mae"], "state": deepcopy(model.state_dict()), "epoch": epoch}
            bad = 0
        else:
            bad += 1
            if bad >= c["patience"]:
                break
    model.load_state_dict(best["state"])
    model.eval()
    tr_pred = predict(model, tensors["train"], c, y_mean_orig, y_std)
    va_pred = predict(model, tensors["val"], c, y_mean_orig, y_std)
    assert np.isfinite(tr_pred).all() and np.isfinite(va_pred).all(), "non-finite prediction array"
    tr_m = metric_block(tensors["train"]["y"].numpy(), tr_pred)
    va_m = metric_block(tensors["val"]["y"].numpy(), va_pred)
    val_y = tensors["val"]["y"].numpy()
    val_df = base["val_df"]
    per_class = {}
    for cls, part in val_df.groupby("class", sort=False):
        idx = part.index.to_numpy()
        per_class[cls] = metric_block(val_y[idx], va_pred[idx])
    unseen = val_df["unseen_compound"].to_numpy(dtype=bool)
    err = va_pred - val_y
    sq = err * err
    out_mask = np.abs(err) > 1.5
    out_share = float(sq[out_mask].sum() / sq.sum()) if sq.sum() > 0 else 0.0
    pred_sd_ratio = float(np.std(va_pred) / np.std(val_y)) if np.std(val_y) > 0 else float("nan")
    return {
        "seed": seed, "train": tr_m, "val": va_m, "per_class": per_class,
        "unseen_compound_mae": metric_block(val_y[unseen], va_pred[unseen])["mae"],
        "pred_sd_ratio": pred_sd_ratio, "out_share": out_share,
        "J": jaggedness([r["val_mae"] for r in rows]), "best_epoch": int(best["epoch"]),
        "early_stop_epoch": int(rows[-1]["epoch"]), "wall_seconds": time.time() - start,
        "val_pred": va_pred, "val_y": val_y, "document_key": val_df["document_key"].astype(str).to_numpy(),
    }


def aggregate(seed_results):
    val_maes = np.array([s["val"]["mae"] for s in seed_results], dtype=float)
    mean, se = mean_se(val_maes)
    train_mse = float(np.mean([s["train"]["mse"] for s in seed_results]))
    val_mse = float(np.mean([s["val"]["mse"] for s in seed_results]))
    r, _ = regime(train_mse, val_mse)
    ens_pred = np.mean(np.stack([s["val_pred"] for s in seed_results], axis=0), axis=0)
    y = seed_results[0]["val_y"]
    ens_err = ens_pred - y
    pred_var = float(np.var(ens_pred))
    calib_slope = float(np.cov(ens_pred, y, ddof=0)[0, 1] / pred_var) if pred_var > 0 else float("nan")
    out = {
        "val_mae_mean": mean, "val_mae_se": se, "val_mae_per_seed": val_maes.tolist(),
        "val_mse": val_mse, "val_rmse": float(np.mean([s["val"]["rmse"] for s in seed_results])),
        "val_pearson": float(np.nanmean([s["val"]["pearson"] for s in seed_results])),
        "val_spearman": float(np.nanmean([s["val"]["spearman"] for s in seed_results])),
        "val_bias": float(np.mean([s["val"]["bias"] for s in seed_results])),
        "pred_sd_ratio": float(np.mean([s["pred_sd_ratio"] for s in seed_results])),
        "train_mae_eval": float(np.mean([s["train"]["mae"] for s in seed_results])),
        "train_mse_eval": train_mse, "r": r, "J": float(np.mean([s["J"] for s in seed_results])),
        "best_epoch_mean": float(np.mean([s["best_epoch"] for s in seed_results])),
        "early_stop_epoch_mean": float(np.mean([s["early_stop_epoch"] for s in seed_results])),
        "out_share": float(np.mean([s["out_share"] for s in seed_results])),
        "unseen_compound_mae": float(np.mean([s["unseen_compound_mae"] for s in seed_results])),
        "wall_seconds": float(np.sum([s["wall_seconds"] for s in seed_results])),
        "ens_val_mae": float(np.abs(ens_err).mean()),
        "ens_val_mse": float(np.mean(ens_err * ens_err)),
        "calib_slope": calib_slope,
    }
    for cls, short in CLASS_TO_COL.items():
        out[f"mae_{short}"] = float(np.nanmean([s["per_class"].get(cls, {}).get("mae", np.nan) for s in seed_results]))
        out[f"pearson_{short}"] = float(np.nanmean([s["per_class"].get(cls, {}).get("pearson", np.nan) for s in seed_results]))
    return out


def config_for_track(track):
    c = deepcopy(REFERENCE)
    c["encoder"] = "morgan" if track == "M" else "unimol"
    return c


def flags_from_agg(agg, config):
    flags = []
    if agg["r"] < 0.5:
        flags.append("OVERFIT")
    if agg["r"] > 0.8:
        flags.append("UNDERFIT")
    if agg["J"] > 0.012:
        flags.append("JAGGED")
    if agg["best_epoch_mean"] <= 5:
        flags.append("EARLY")
    if agg["best_epoch_mean"] >= 0.6 * config["max_epochs"] or agg["early_stop_epoch_mean"] >= config["max_epochs"] - 1:
        flags.append("SLOW")
    if agg["pred_sd_ratio"] < 0.75:
        flags.append("COMPRESSED")
    if agg["out_share"] > 0.5:
        flags.append("OUTLIERS")
    if agg["mae_WT"] - agg["val_mae_mean"] > 0.1:
        flags.append("WTWEAK")
    return flags


def one_change(parent, child, changed):
    dependents = {
        "lr": {"patience", "max_epochs"},
        "loss": {"huber_delta"},
        "paper_offset": {"paper_weight"},
        "scheduler": {"warmup"},
        "hidden_dim": {"n_hidden"},
    }
    diffs = [k for k in REFERENCE if parent.get(k) != child.get(k)]
    allowed = {changed} | dependents.get(changed, set())
    bad = [d for d in diffs if d not in allowed]
    if bad or changed not in diffs:
        raise AssertionError(f"expected only {changed} change, got {diffs}")


def candidate_value(parent, family, flags, track, tried):
    c = deepcopy(parent)
    reason = ",".join(flags) if flags else "NOFLAGS"
    if family == "F1":
        ladder = []
        if "JAGGED" in flags or "EARLY" in flags:
            ladder = [("lr", 3e-4, {"patience": 50, "max_epochs": 400}), ("lr", 1e-4, {"patience": 80, "max_epochs": 400})]
        elif "SLOW" in flags:
            ladder = [("lr", 3e-3, {})]
        ladder += [("scheduler", "plateau", {}), ("scheduler", "cosine", {}), ("scheduler", "warmup5", {"warmup": 5})]
    elif family == "F2":
        if "OVERFIT" in flags:
            drops = [0.35, 0.5] if track == "M" else [0.4, 0.0]
            ladder = [("encoder_wd", 1e-3, {}), ("encoder_wd", 1e-2, {}), ("encoder_wd", 1e-1, {})]
            ladder += [("input_dropout", d, {}) for d in drops]
            ladder += [("head_dropout", 0.3, {}), ("head_dropout", 0.45, {}), ("head_wd", 1e-3, {})]
        elif "UNDERFIT" in flags or "COMPRESSED" in flags:
            ladder = [("encoder_wd", 1e-5, {}), ("head_dropout", 0.0, {}), ("input_dropout", 0.0, {})]
        else:
            ladder = [("head_dropout", 0.25, {})]
    elif family == "F3":
        if "JAGGED" in flags:
            ladder = [("beta1", 0.95, {}), ("beta2", 0.99, {}), ("eps", 1e-6, {})]
        elif "SLOW" in flags:
            ladder = [("beta1", 0.8, {}), ("beta2", 0.95, {})]
        else:
            ladder = [("optimizer", "adam", {}), ("amsgrad", True, {}), ("beta2", 0.99, {}), ("batch", 128, {}), ("batch", 32, {})]
    elif family == "F4":
        if "OVERFIT" in flags:
            ladder = [("widths", (128,), {}), ("d", 64, {}), ("hidden_dim", 32, {}), ("n_hidden", 1, {})]
        elif "UNDERFIT" in flags or "COMPRESSED" in flags:
            ladder = [("widths", (512, 256), {}), ("d", 256, {}), ("hidden_dim", 128, {}), ("n_hidden", 3, {})]
        else:
            ladder = [("widths", (512, 256), {}), ("widths", (128,), {})]
    elif family == "F5":
        ladder = [("init", "he_normal", {}), ("init", "he_uniform", {}), ("init", "xavier_uniform", {})]
    else:
        ladder = [("loss", "huber", {"huber_delta": 1.0})]
    for param, value, deps in ladder:
        key = (family, param, json.dumps(csv_value(value), sort_keys=True))
        if parent.get(param) == value or key in tried:
            continue
        old = parent.get(param)
        c[param] = value
        c.update(deps)
        one_change(parent, c, param)
        return c, param, old, value, f"{reason}; {family} selected {param} -> {value}"
    return None, "", "", "", f"{reason}; {family} skipped no untried value"


def history_rows():
    if not OUT_CSV.exists():
        return []
    with open(OUT_CSV, newline="") as f:
        return list(csv.DictReader(f))


def migrate_header_for_v2_continuation():
    if not OUT_CSV.exists():
        return
    with open(OUT_CSV, newline="") as f:
        reader = csv.DictReader(f)
        old_cols = list(reader.fieldnames or [])
        old_rows = list(reader)
    additions = ["ens_val_mae", "ens_val_mse", "calib_slope"]
    if all(c in old_cols for c in additions):
        return
    if any(c in old_cols for c in additions):
        raise AssertionError(f"partial migrated header: {old_cols}")
    new_cols = old_cols + additions
    tmp = OUT_CSV.with_name(OUT_CSV.name + ".tmp")
    try:
        with open(tmp, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=new_cols)
            writer.writeheader()
            for row in old_rows:
                out = dict(row)
                for col in additions:
                    out[col] = ""
                writer.writerow(out)
            f.flush()
            os.fsync(f.fileno())
        with open(tmp, newline="") as f:
            check = csv.DictReader(f)
            check_cols = list(check.fieldnames or [])
            check_rows = list(check)
        if check_cols[:len(old_cols)] != old_cols or check_cols[len(old_cols):] != additions:
            raise AssertionError("migrated header order mismatch")
        if len(check_rows) != len(old_rows):
            raise AssertionError("migrated row count mismatch")
        for old, new in zip(old_rows, check_rows):
            for col in old_cols:
                if old[col] != new[col]:
                    raise AssertionError(f"migrated value mismatch column={col}")
            for col in additions:
                if new[col] != "":
                    raise AssertionError(f"new column not blank for old row: {col}")
        os.replace(tmp, OUT_CSV)
        print(f"HEADER_MIGRATION added {','.join(additions)} rows={len(old_rows)}", flush=True)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def row_to_config(row):
    c = {}
    for k in ["encoder"] + list(REFERENCE):
        c[k] = parse_value(k, row[k])
    return c


def rebuild_state(rows):
    state = {"M": {"best": None, "step": 0, "tried": set()}, "U": {"best": None, "step": 0, "tried": set()}}
    for r in rows:
        if r.get("decision") in {"BOOT", "CONFIRM"}:
            continue
        seeds = r.get("seeds", "")
        if seeds and seeds != "0,1,2":
            raise AssertionError(f"resume seed mismatch in {r.get('run_id')}: {seeds}")
        tr = r["track"]
        if tr not in state:
            continue
        state[tr]["step"] = max(state[tr]["step"], int(r["step"]))
        if r["decision"] in {"REFERENCE", "PROMOTED"}:
            state[tr]["best"] = r
        if r["decision"] in {"PROMOTED", "REJECTED"}:
            state[tr]["tried"].add((r["family"], r["changed_param"], json.dumps(r["new_value"], sort_keys=True)))
    return state


def append_row(row):
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    exists = OUT_CSV.exists()
    with open(OUT_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if not exists:
            w.writeheader()
        w.writerow({k: csv_value(row.get(k, "")) for k in CSV_COLUMNS})
        f.flush()
        os.fsync(f.fileno())


def make_row(run_id, track, step, family, parent_run, changed_param, old_value, new_value, trigger, decision, seeds, c, agg, parent_seed_maes=None):
    seeds_better = ""
    if parent_seed_maes is not None:
        seeds_better = int(sum(n < p for n, p in zip(agg["val_mae_per_seed"], parent_seed_maes)))
    row = {"run_id": run_id, "track": track, "step": step, "family": family, "parent_run": parent_run,
           "changed_param": changed_param, "old_value": old_value, "new_value": new_value, "trigger": trigger,
           "decision": decision, "seeds": stringify_seeds(seeds), "seeds_better_than_parent": seeds_better,
           "boot_mean_diff": "", "boot_lo": "", "boot_hi": ""}
    row.update(c)
    row.update(agg)
    return row


def run_config(base, track, step, family, run_id, c, parent_row, trigger, changed_param, old_value,
               new_value, decision_ref=False, seeds=None, decision_override=None):
    seeds = SEARCH_SEEDS if seeds is None else seeds
    seed_results = [fit_seed(base, c, s) for s in seeds]
    agg = aggregate(seed_results)
    parent_seed_maes = None
    parent_run = ""
    if parent_row is not None:
        parent_run = parent_row["run_id"]
        parent_seed_maes = parent_row["val_mae_per_seed"]
        if isinstance(parent_seed_maes, str):
            parent_seed_maes = ast.literal_eval(parent_seed_maes)
    if decision_override is not None:
        decision = decision_override
    elif decision_ref:
        decision = "REFERENCE"
    else:
        decision = "PROMOTED" if agg["val_mae_mean"] < float(parent_row["val_mae_mean"]) else "REJECTED"
    row = make_row(run_id, track, step, family, parent_run, changed_param, old_value, new_value, trigger, decision, seeds, c, agg, parent_seed_maes)
    append_row(row)
    print(f"{run_id} {decision} val_mae_mean={agg['val_mae_mean']:.9f} r={agg['r']:.4f} J={agg['J']:.5f} wall={agg['wall_seconds']:.1f}s", flush=True)
    return row, seed_results


def run_parity(base):
    print("PARITY start", flush=True)
    for encoder, expected in PARITY.items():
        c = config_for_track("M" if encoder == "morgan" else "U")
        got = []
        for seed in SEARCH_SEEDS:
            sr = fit_seed(base, c, seed)
            got.append(sr["val"]["mae"])
        for seed, g, e in zip(SEARCH_SEEDS, got, expected):
            if abs(g - e) > 1e-6:
                raise AssertionError(f"parity failure {encoder} seed {seed}: got {g}, expected {e}")
        print(f"PARITY {encoder} PASS {got}", flush=True)


def diagnostics_text(row):
    c = row_to_config(row)
    agg = {"r": float(row["r"]), "J": float(row["J"]), "best_epoch_mean": float(row["best_epoch_mean"]),
           "early_stop_epoch_mean": float(row["early_stop_epoch_mean"]), "pred_sd_ratio": float(row["pred_sd_ratio"]),
           "out_share": float(row["out_share"]), "mae_WT": float(row["mae_WT"]), "val_mae_mean": float(row["val_mae_mean"])}
    return flags_from_agg(agg, c), c, agg


def run_stage_first():
    require_python()
    torch.set_num_threads(4)
    base = prepare_base()
    run_parity(base)
    rows = history_rows()
    state = rebuild_state(rows)
    stage_start = time.time()
    completed_walls = [float(r["wall_seconds"]) for r in rows if r.get("decision") in {"REFERENCE", "PROMOTED", "REJECTED"} and r.get("seeds") == "0,1,2"]
    order = []
    family_by_step = {2: "F1", 3: "F2", 4: "F3", 5: "F4", 6: "F5"}
    for step in range(1, 7):
        for track in ["M", "U"]:
            if state[track]["step"] >= step:
                continue
            if completed_walls:
                elapsed = time.time() - stage_start
                avg = float(np.mean(completed_walls))
                if elapsed + avg > 14 * 60:
                    print(f"TIMEBOX stop before {track}{step:02d}: elapsed={elapsed:.1f}s avg_run={avg:.1f}s", flush=True)
                    print_summary()
                    return
            run_id = f"{track}{step:02d}"
            if step == 1:
                c = config_for_track(track)
                row, _ = run_config(base, track, step, "REF", run_id, c, None, "reference", "", "", "", True)
                state[track]["best"] = row
                state[track]["step"] = step
                completed_walls.append(float(row["wall_seconds"]))
                order.append(row)
                continue
            best = state[track]["best"]
            flags, best_cfg, best_agg = diagnostics_text(best)
            family = family_by_step[step]
            cand, changed, old, new, trigger = candidate_value(best_cfg, family, flags, track, state[track]["tried"])
            if cand is None:
                skip = make_row(run_id, track, step, family, best["run_id"], "", "", "", trigger, "SKIPPED", SEARCH_SEEDS, best_cfg, best_agg)
                append_row(skip)
                print(f"{run_id} SKIPPED {trigger}", flush=True)
                state[track]["step"] = step
                order.append(skip)
                continue
            row, _ = run_config(base, track, step, family, run_id, cand, best, trigger, changed, old, new)
            state[track]["tried"].add((family, changed, json.dumps(csv_value(new), sort_keys=True)))
            if row["decision"] == "PROMOTED":
                state[track]["best"] = row
            state[track]["step"] = step
            completed_walls.append(float(row["wall_seconds"]))
            order.append(row)
    print_summary()


def print_summary():
    rows = history_rows()
    print("STAGE SUMMARY", flush=True)
    for r in rows:
        if r.get("track") in {"M", "U"} and r.get("step") and int(r["step"]) <= 6:
            print(f"{r['run_id']} {r['decision']} val_mae_mean={r['val_mae_mean']} r={r['r']} J={r['J']} wall={r['wall_seconds']}", flush=True)
    state = rebuild_state(rows)
    for track in ["M", "U"]:
        best = state[track]["best"]
        if best:
            print(f"BEST {track}: {best['run_id']} val_mae_mean={best['val_mae_mean']}", flush=True)
    cmd = f"cd {cfg.ROOT} && {sys.executable} -m h3_selectivity.models.tune_h1_v2 --stage first"
    print(f"RESUME_COMMAND: {cmd}", flush=True)


REG_MOVES = [
    ("encoder_wd", 1e-2, {}, "encoder_wd 1e-2"),
    ("input_dropout", 0.4, {}, "input_dropout 0.4"),
    ("head_dropout", 0.3, {}, "head_dropout 0.3"),
    ("loss", "huber", {"huber_delta": 1.0}, "loss huber 1.0"),
    ("paper_offset", True, {"paper_weight": 1.0}, "paper_offset on (1.0)"),
    ("encoder_wd", 1e-1, {}, "encoder_wd 1e-1"),
    ("head_dropout", 0.45, {}, "head_dropout 0.45"),
    ("head_wd", 1e-3, {}, "head_wd 1e-3"),
    ("hidden_dim", 32, {"n_hidden": 1}, "hidden_dim 32 with n_hidden 1"),
    ("lam", 0.1, {}, "lam 0.1"),
    ("lr", 3e-4, {"patience": 50}, "lr 3e-4 with patience 50"),
    ("batch", 128, {}, "batch 128"),
]


def row_by_id(rows, run_id):
    for row in rows:
        if row.get("run_id") == run_id:
            return row
    return None


def max_u_number(rows):
    nums = []
    for row in rows:
        rid = row.get("run_id", "")
        if len(rid) == 3 and rid.startswith("U") and rid[1:].isdigit():
            nums.append(int(rid[1:]))
    return max(nums) if nums else 0


def move_signature(param, value):
    return (param, json.dumps(csv_value(value), sort_keys=True))


def apply_reg_move(parent_cfg, move):
    param, value, deps, label = move
    cand = deepcopy(parent_cfg)
    old = cand.get(param)
    cand[param] = value
    cand.update(deps)
    one_change(parent_cfg, cand, param)
    return cand, param, old, value, label


def trigger_for_regularization(best_row, label):
    flags, _, _ = diagnostics_text(best_row)
    return (f"r={float(best_row['r']):.4f}; J={float(best_row['J']):.5f}; "
            f"pred_sd_ratio={float(best_row['pred_sd_ratio']):.4f}; "
            f"{','.join(flags) if flags else 'NOFLAGS'}; regularization chain move {label}")


def regularization_rows_done(rows):
    done = set()
    for row in rows:
        if row.get("track") == "U" and row.get("step") and int(row["step"] or 0) >= 7:
            if row.get("decision") in {"PROMOTED", "REJECTED"}:
                done.add(move_signature(row.get("changed_param"), row.get("new_value")))
    return done


def run_regularization_chain(base, rows):
    best = row_by_id(rows, "U06")
    if best is None:
        raise AssertionError("U06 not found in CSV")
    for row in rows:
        if row.get("track") == "U" and row.get("decision") == "PROMOTED" and row.get("run_id", "") >= "U07":
            best = row
    done = regularization_rows_done(rows)
    run_n = max_u_number(rows) + 1
    train_runs = len([r for r in rows if r.get("track") == "U" and r.get("step") and int(r["step"] or 0) >= 7 and r.get("decision") in {"PROMOTED", "REJECTED"}])
    last_rejected = None
    retried = set()
    move_idx = 0
    while train_runs < 12 and move_idx < len(REG_MOVES):
        move = REG_MOVES[move_idx]
        move_idx += 1
        sig = move_signature(move[0], move[1])
        best_cfg = row_to_config(best)
        if best_cfg.get(move[0]) == move[1] or sig in done:
            continue
        cand, changed, old, new, label = apply_reg_move(best_cfg, move)
        run_id = f"U{run_n:02d}"
        run_n += 1
        trigger = trigger_for_regularization(best, label)
        row, _ = run_config(base, "U", run_n - 1, "REG", run_id, cand, best, trigger, changed, old, new)
        done.add(sig)
        train_runs += 1
        print(f"{run_id} {row['decision']} val_mae_mean={row['val_mae_mean']}", flush=True)
        if row["decision"] == "PROMOTED":
            best = row
            if float(row["r"]) < 0.3 and last_rejected is not None:
                retry_sig = move_signature(last_rejected[0][0], last_rejected[0][1])
                if retry_sig not in retried and train_runs < 12:
                    retried.add(retry_sig)
                    retry_move = last_rejected[0]
                    best_cfg = row_to_config(best)
                    if best_cfg.get(retry_move[0]) != retry_move[1]:
                        cand, changed, old, new, label = apply_reg_move(best_cfg, retry_move)
                        run_id = f"U{run_n:02d}"
                        run_n += 1
                        trigger = trigger_for_regularization(best, "retry previous rejected: " + label)
                        row, _ = run_config(base, "U", run_n - 1, "REG_RETRY", run_id, cand, best, trigger, changed, old, new)
                        done.add(move_signature(retry_move[0], retry_move[1]))
                        train_runs += 1
                        print(f"{run_id} {row['decision']} val_mae_mean={row['val_mae_mean']}", flush=True)
                        if row["decision"] == "PROMOTED":
                            best = row
                        else:
                            last_rejected = (retry_move, row)
        else:
            last_rejected = (move, row)
    return best


def ensemble_from_seed_results(seed_results):
    pred = np.mean(np.stack([s["val_pred"] for s in seed_results], axis=0), axis=0)
    return pd.DataFrame({"document_key": seed_results[0]["document_key"], "delta": seed_results[0]["val_y"], "pred": pred})


def append_boot_row(run_id, first_label, second_label, first_df, second_df):
    from . import metrics
    df = pd.DataFrame({
        "document_key": first_df["document_key"].to_numpy(),
        "delta": first_df["delta"].to_numpy(),
        "first": first_df["pred"].to_numpy(),
        "second": second_df["pred"].to_numpy(),
    })
    assert np.array_equal(first_df["document_key"].to_numpy(), second_df["document_key"].to_numpy())
    assert np.allclose(first_df["delta"].to_numpy(), second_df["delta"].to_numpy())
    diff, lo, hi = metrics.paired_mae_diff(df, "first", "second", n_boot=2000, seed=0)
    row = {"run_id": run_id, "track": "BOOT", "step": "", "family": "BOOT", "parent_run": "",
           "changed_param": "", "old_value": second_label, "new_value": first_label,
           "trigger": f"paired paper bootstrap {first_label} minus {second_label}", "decision": "BOOT",
           "seeds": stringify_seeds(FRESH_SEEDS), "boot_mean_diff": diff, "boot_lo": lo, "boot_hi": hi}
    append_row(row)
    print(f"{run_id} BOOT {first_label} minus {second_label}: diff={diff} lo={lo} hi={hi}", flush=True)


def confirm_and_bootstrap(base, final_best):
    rows = history_rows()
    u01 = row_by_id(rows, "U01")
    u06 = row_by_id(rows, "U06")
    m06 = row_by_id(rows, "M06")
    if u01 is None or u06 is None or m06 is None:
        raise AssertionError("required U01/U06/M06 rows missing")
    confirm_specs = []
    if final_best["run_id"] == "U06":
        confirm_specs.append(("CONF_U06_FINAL", "U", row_to_config(u06), "CONF_U06 = CONF_FINAL_BEST"))
    else:
        confirm_specs.append(("CONF_FINAL_BEST", "U", row_to_config(final_best), "final BEST fresh seeds"))
        confirm_specs.append(("CONF_U06", "U", row_to_config(u06), "U06 fresh seeds"))
    confirm_specs.append(("CONF_U01", "U", row_to_config(u01), "U01 Uni-Mol reference fresh seeds"))
    confirm_specs.append(("CONF_M06", "M", row_to_config(m06), "M06 Morgan best fresh seeds"))
    ensembles = {}
    for run_id, track, cfg_confirm, trigger in confirm_specs:
        existing = row_by_id(history_rows(), run_id)
        if existing is not None:
            raise AssertionError(f"confirm row already exists without in-memory predictions: {run_id}")
        row, seed_results = run_config(base, track, "CONF", "CONF", run_id, cfg_confirm, None, trigger, "", "", "", seeds=FRESH_SEEDS, decision_override="CONFIRM")
        ensembles[run_id] = ensemble_from_seed_results(seed_results)
        print(f"{run_id} CONFIRM val_mae_mean={row['val_mae_mean']} ens_val_mae={row['ens_val_mae']}", flush=True)
    if final_best["run_id"] == "U06":
        print("BOOT final BEST vs U06 not applicable: same config", flush=True)
        final_key = "CONF_U06_FINAL"
    else:
        final_key = "CONF_FINAL_BEST"
        append_boot_row("BOOT_FINAL_vs_U06", "final BEST", "U06", ensembles[final_key], ensembles["CONF_U06"])
    append_boot_row("BOOT_FINAL_vs_U01", "final BEST", "U01", ensembles[final_key], ensembles["CONF_U01"])
    append_boot_row("BOOT_FINAL_vs_M06", "final BEST", "M06", ensembles[final_key], ensembles["CONF_M06"])


def run_stage_regularize():
    require_python()
    torch.set_num_threads(4)
    migrate_header_for_v2_continuation()
    base = prepare_base()
    rows = history_rows()
    for row in rows:
        if row.get("decision") not in {"CONFIRM", "BOOT"} and row.get("seeds"):
            assert row["seeds"] == "0,1,2", f"seed mismatch in {row.get('run_id')}: {row.get('seeds')}"
    final_best = run_regularization_chain(base, rows)
    confirm_and_bootstrap(base, final_best)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["first", "parity", "regularize"], default="first")
    args = p.parse_args()
    if args.stage == "parity":
        require_python(); torch.set_num_threads(4); run_parity(prepare_base())
    elif args.stage == "regularize":
        run_stage_regularize()
    else:
        run_stage_first()


if __name__ == "__main__":
    main()
