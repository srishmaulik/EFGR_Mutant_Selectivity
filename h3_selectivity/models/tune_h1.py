"""First-round H1 tuning script and shared helpers (data loading, features, model building)."""
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import config as cfg, data_h1, features, features_unimol, groupings, nn_data_h1, nn_models, train
from .nn_models_unimol import DeepUniMolPhyschemEncoder
from . import tune_h1_report as report


UNIMOL_NPZ = cfg.OUT_DIR / "h1_embeddings" / "unimol" / "unimol_cls_safe.npz"
UNIMOL_SHA = "6ad2d40a83c4dc8d34f843fead65b854027162881e37af9cc0c2cb217c20b37c"
REPORT_DIR = cfg.OUT_DIR / "h1_embeddings" / "training_reports"
SEEDS = [0, 1, 2]


DEFAULT = {
    "encoder": "morgan", "widths": (256, 128), "d": 128, "input_dropout": 0.2,
    "phys_hidden": 16, "hidden_dim": 64, "n_hidden": 2, "head_dropout": 0.15,
    "optimizer": "adamw", "lr": 1e-3, "encoder_wd": 1e-4, "head_wd": 0.0,
    "beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "amsgrad": False,
    "batch": 64, "patience": 30, "max_epochs": 300, "scheduler": "none",
    "grad_clip": None, "loss": "mse", "huber_delta": None, "lam": 0.0,
    "geno_dim": 16, "paper_offset": False, "paper_weight": 1.0, "init": "default",
}


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def load_train_val():
    h1 = data_h1.load()
    rows = h1.rows[h1.rows["split"].isin(["train", "val"])].reset_index(drop=True)
    assert not rows["split"].eq("test").any()
    train_df = rows[rows["split"].eq("train")].reset_index(drop=True)
    val_df = rows[rows["split"].eq("val")].reset_index(drop=True)
    assert len(train_df) == 6670, len(train_df)
    assert len(val_df) == 1002, len(val_df)
    return train_df, val_df


def compound_union(train_df, val_df):
    cols = ["resolved_compound_id", "ik14", "smiles"]
    return pd.concat([train_df[cols], val_df[cols]], ignore_index=True).drop_duplicates()


def prepare_features(train_df, val_df):
    compounds = compound_union(train_df, val_df)
    feats = features.featurize(compounds)
    assert len(feats.ids) == 4016, len(feats.ids)
    phys_scaler = features.fit_scaler(feats, train_df["ik14"])
    morgan_bits, phys = nn_data_h1.mol_tensors(feats, phys_scaler)
    raw_u = features_unimol.align_embeddings(feats, UNIMOL_NPZ)
    u_scaler = features_unimol.fit_scaler(feats, raw_u, train_df["ik14"])
    unimol_bits = torch.from_numpy(features_unimol.apply_scaler(raw_u, u_scaler))
    return feats, phys_scaler, u_scaler, {"morgan": morgan_bits, "unimol": unimol_bits}, phys


def maps_and_tensors(train_df, val_df, feats, cfg_run):
    map_df = pd.concat([train_df, val_df], ignore_index=True)
    group_map, n_gates = groupings.make_grouping("class", map_df, seed=0, col="genotype_label")
    geno_map, n_geno = groupings.make_grouping("singleton", map_df, col="genotype_label")
    token_map = groupings.token_map(map_df, col="genotype_label")
    paper_map = nn_data_h1.build_paper_map(train_df) if cfg_run["paper_offset"] else {}
    tensors = {
        "train": nn_data_h1.split_tensors_h1(train_df, feats, group_map, geno_map, token_map, paper_map),
        "val": nn_data_h1.split_tensors_h1(val_df, feats, group_map, geno_map, token_map, paper_map),
    }
    if not cfg_run["paper_offset"]:
        tensors["train"]["paper"] = torch.zeros(len(train_df), dtype=torch.long)
        tensors["val"]["paper"] = torch.zeros(len(val_df), dtype=torch.long)
    assert tensors["val"]["paper"].eq(0).all()
    return group_map, n_gates, geno_map, n_geno, token_map, paper_map, tensors


def apply_init(model, init, y_mean):
    if init == "default":
        return
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and not name.startswith("readout"):
            if init == "he_normal":
                torch.nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            elif init == "he_uniform":
                torch.nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
            elif init == "xavier_uniform":
                torch.nn.init.xavier_uniform_(module.weight)
            else:
                raise ValueError(init)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
    torch.nn.init.constant_(model.readout.bias, float(y_mean))
    assert torch.allclose(model.readout.bias, torch.full_like(model.readout.bias, float(y_mean)))


def build_model(bits_by_encoder, phys, n_gates, n_geno, cfg_run, y_mean):
    train.set_seed(cfg_run["seed"])
    bits = bits_by_encoder[cfg_run["encoder"]]
    if cfg_run["encoder"] == "morgan":
        enc = nn_models.DeepMorganPhyschemEncoder(bits, phys, d=cfg_run["d"], widths=cfg_run["widths"],
                                                  bit_dropout=cfg_run["input_dropout"], phys_hidden=cfg_run["phys_hidden"])
    else:
        enc = DeepUniMolPhyschemEncoder(bits, phys, d=cfg_run["d"], widths=cfg_run["widths"],
                                        bit_dropout=cfg_run["input_dropout"], phys_hidden=cfg_run["phys_hidden"])
    n_papers = int(cfg_run.get("n_papers", 0)) if cfg_run["paper_offset"] else 0
    model = nn_models.GatedHeadMLP(enc, n_gates=n_gates, n_assay=len(cfg.H1_FORMATS), n_geno=n_geno,
                                  geno_dim=cfg_run["geno_dim"], n_tokens=0, n_papers=n_papers,
                                  hidden_dim=cfg_run["hidden_dim"], n_hidden=cfg_run["n_hidden"],
                                  dropout=cfg_run["head_dropout"], y_mean=y_mean,
                                  paper_weight=cfg_run["paper_weight"])
    apply_init(model, cfg_run["init"], y_mean)
    return model


def loss_value(pred, y, cfg_run):
    if cfg_run["loss"] == "mse":
        return F.mse_loss(pred, y)
    if cfg_run["loss"] == "huber":
        return F.huber_loss(pred, y, delta=float(cfg_run["huber_delta"]))
    raise ValueError(cfg_run["loss"])


def optimizer_for(model, cfg_run):
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    if cfg_run["optimizer"] == "adamw":
        return torch.optim.AdamW([{"params": enc, "weight_decay": cfg_run["encoder_wd"]},
                                  {"params": rest, "weight_decay": cfg_run["head_wd"]}],
                                 lr=cfg_run["lr"], betas=(cfg_run["beta1"], cfg_run["beta2"]),
                                 eps=cfg_run["eps"], amsgrad=cfg_run["amsgrad"])
    if cfg_run["optimizer"] == "adam_l2":
        return torch.optim.Adam([{"params": enc, "weight_decay": cfg_run["encoder_wd"]},
                                 {"params": rest, "weight_decay": cfg_run["head_wd"]}], lr=cfg_run["lr"])
    if cfg_run["optimizer"] == "sgd":
        return torch.optim.SGD([{"params": enc, "weight_decay": cfg_run["encoder_wd"]},
                                {"params": rest, "weight_decay": cfg_run["head_wd"]}],
                               lr=cfg_run["lr"], momentum=cfg_run.get("momentum", 0.9), nesterov=True)
    if cfg_run["optimizer"] == "rmsprop":
        return torch.optim.RMSprop([{"params": enc, "weight_decay": cfg_run["encoder_wd"]},
                                    {"params": rest, "weight_decay": cfg_run["head_wd"]}], lr=cfg_run["lr"])
    raise ValueError(cfg_run["optimizer"])


def predict(model, tensors):
    model.eval()
    with torch.no_grad():
        out = model(tensors)
    assert torch.isfinite(out).all(), "non-finite prediction"
    return out.detach().numpy()


def metric_block(y, pred):
    y = np.asarray(y, dtype=float); pred = np.asarray(pred, dtype=float)
    err = pred - y
    pear = np.nan if np.ptp(y) == 0 or np.ptp(pred) == 0 else float(np.corrcoef(y, pred)[0, 1])
    spear = np.nan if np.ptp(y) == 0 or np.ptp(pred) == 0 else float(np.corrcoef(pd.Series(y).rank(), pd.Series(pred).rank())[0, 1])
    return {"mae": float(np.abs(err).mean()), "mse": float(np.mean(err * err)),
            "rmse": float(np.sqrt(np.mean(err * err))), "pearson": pear, "spearman": spear,
            "bias": float(err.mean())}


def fit_seed(cfg_run, ctx, run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_seed = dict(cfg_run)
    group_map, n_gates, geno_map, n_geno, token_map, paper_map, tensors = maps_and_tensors(ctx["train_df"], ctx["val_df"], ctx["feats"], cfg_seed)
    cfg_seed["n_papers"] = len(paper_map)
    model = build_model(ctx["bits"], ctx["phys"], n_gates, n_geno, cfg_seed, float(tensors["train"]["y"].mean()))
    opt = optimizer_for(model, cfg_seed)
    scheduler = None
    if cfg_seed["scheduler"] == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=8)
    g = torch.Generator().manual_seed(cfg_seed["seed"])
    tr = tensors["train"]
    best = {"mae": float("inf"), "state": None, "epoch": -1}
    bad = 0; rows = []
    start = time.time()
    for epoch in range(cfg_seed["max_epochs"]):
        model.train(); perm = torch.randperm(len(tr["y"]), generator=g)
        for i in range(0, len(perm), cfg_seed["batch"]):
            b = {k: v[perm[i:i + cfg_seed["batch"]]] for k, v in tr.items()}
            loss = loss_value(model(b), b["y"], cfg_seed)
            if cfg_seed["lam"] > 0 and hasattr(model, "penalty"):
                loss = loss + cfg_seed["lam"] * model.penalty()
            assert torch.isfinite(loss), "non-finite loss"
            opt.zero_grad(); loss.backward()
            if cfg_seed["grad_clip"] is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg_seed["grad_clip"])
            opt.step()
        tr_pred = predict(model, tensors["train"]); va_pred = predict(model, tensors["val"])
        tr_m = metric_block(tensors["train"]["y"].numpy(), tr_pred)
        va_m = metric_block(tensors["val"]["y"].numpy(), va_pred)
        rows.append({"epoch": epoch, "train_loss": tr_m["mse"], "train_mae": tr_m["mae"],
                     "val_mae": va_m["mae"], "val_mse": va_m["mse"]})
        if scheduler is not None:
            scheduler.step(va_m["mae"])
        if va_m["mae"] < best["mae"] - 1e-4:
            best = {"mae": va_m["mae"], "state": copy.deepcopy(model.state_dict()), "epoch": epoch}
            bad = 0
        else:
            bad += 1
            if bad >= cfg_seed["patience"]:
                break
    model.load_state_dict(best["state"]); model.eval()
    tr_pred = predict(model, tensors["train"]); va_pred = predict(model, tensors["val"])
    tr_m = metric_block(tensors["train"]["y"].numpy(), tr_pred)
    va_m = metric_block(tensors["val"]["y"].numpy(), va_pred)
    val_df = ctx["val_df"]
    per_class = {}
    for cls, part in val_df.groupby("class"):
        idx = part.index.to_numpy()
        per_class[cls] = metric_block(tensors["val"]["y"].numpy()[idx], va_pred[idx])
    unseen = val_df["unseen_compound"].to_numpy(dtype=bool)
    unseen_mae = metric_block(tensors["val"]["y"].numpy()[unseen], va_pred[unseen])["mae"]
    log = pd.DataFrame(rows); log.to_csv(run_dir / f"epoch_log_seed{cfg_seed['seed']}.csv", index=False)
    np.save(run_dir / f"val_pred_seed{cfg_seed['seed']}.npy", va_pred.astype(np.float32))
    return {"seed": cfg_seed["seed"], "best_epoch": best["epoch"], "early_stop_epoch": int(log["epoch"].iloc[-1]),
            "train": tr_m, "val": va_m, "per_class": per_class, "unseen_mae": unseen_mae,
            "J": report.jaggedness(log["val_mae"]), "wall_time": time.time() - start, "state": model.state_dict()}


def aggregate(seed_results):
    maes = np.array([s["val"]["mae"] for s in seed_results])
    mses = np.array([s["val"]["mse"] for s in seed_results])
    M, SE = report.mean_se(maes)
    train_mse = float(np.mean([s["train"]["mse"] for s in seed_results])); val_mse = float(mses.mean())
    r, reg = report.regime(train_mse, val_mse)
    J = float(np.mean([s["J"] for s in seed_results]))
    pearson = float(np.nanmean([s["val"]["pearson"] for s in seed_results]))
    wt = float(np.mean([s["per_class"].get("WT", {"mae": np.nan})["mae"] for s in seed_results]))
    unseen = float(np.mean([s["unseen_mae"] for s in seed_results]))
    return {"M": M, "SE": SE, "val_mse": val_mse, "pearson": pearson, "WT_mae": wt,
            "unseen_mae": unseen, "r": r, "regime": reg, "J": J,
            "seed_maes": maes.tolist(), "seed_mses": mses.tolist()}


def dry_run_table():
    return [
        {"condition": "start", "next": "R01 Morgan reference"},
        {"condition": "R01 complete", "next": "R02 Uni-Mol reference"},
        {"condition": "R02 M <= R01 M - 0.015", "next": "track=UNIMOL; S1b he_normal"},
        {"condition": "abs(R02 M - R01 M) < 0.015", "next": "track=UNIMOL; S1b he_normal; mirror Morgan at S6"},
        {"condition": "R02 M >= R01 M + 0.015", "next": "R03 Uni-Mol input_dropout=0.0"},
        {"condition": "R03 improved vs R02 and within 0.015 of Morgan", "next": "track=UNIMOL; S1b he_normal"},
        {"condition": "R03 not improved vs R02", "next": "R04 Uni-Mol input_dropout=0.4 encoder_wd=1e-3"},
        {"condition": "R04 still worse than Morgan by >=0.015", "next": "track=MORGAN; S1b he_normal"},
        {"condition": "S1b he_normal IMPROVED", "next": "he_uniform"},
        {"condition": "S1b he_normal NEUTRAL", "next": "keep default; S2 by J"},
        {"condition": "S1b he_normal WORSE", "next": "revert default; S2 by J"},
        {"condition": "S2 INC unstable", "next": "lr=3e-4 patience=50"},
        {"condition": "S2 INC stable", "next": "batch=128"},
    ]


def make_cfg(base, run_id, seed, **kw):
    d = dict(base); d.update(kw); d["run_id"] = run_id; d["seed"] = seed; return d


def run_config(run_id, base_cfg, ctx, report_dir, ledger_rows, run_sections, incumbent=None, parent=None, move="", reason="", noninferiority=False):
    run_dir = report_dir / "runs" / run_id; run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "results.json").exists():
        res = json.loads((run_dir / "results.json").read_text()); return res
    seed_results = []
    for s in base_cfg.get("seeds", SEEDS):
        cfg_s = dict(base_cfg); cfg_s["seed"] = s
        seed_results.append(fit_seed(cfg_s, ctx, run_dir))
        print(f"{run_id} seed{s} val_mae={seed_results[-1]['val']['mae']:.6f} best_epoch={seed_results[-1]['best_epoch']}", flush=True)
    agg = aggregate(seed_results)
    if incumbent is None:
        ver = "INC"
    else:
        ver = report.verdict(agg, incumbent["agg"], agg["seed_maes"], incumbent["agg"]["seed_maes"], noninferiority)
    cfg_json = {k: (list(v) if isinstance(v, tuple) else v) for k, v in base_cfg.items()}
    out = {"run_id": run_id, "parent": parent, "move": move, "reason": reason, "config": cfg_json,
           "seeds": [{k: v for k, v in sr.items() if k != "state"} for sr in seed_results], "agg": agg, "verdict": ver}
    report.write_json(run_dir / "config.json", {"config": cfg_json, "parent": parent, "move": move, "reason": reason,
                                                "git": git_hash(), "unimol_sha": UNIMOL_SHA if base_cfg["encoder"] == "unimol" else None})
    report.write_json(run_dir / "results.json", out)
    ledger_rows.append({"run_id": run_id, "encoder": base_cfg["encoder"], **agg, "verdict": ver})
    run_sections.append(f"## {run_id}\nparent: {parent}\nmove: {move}\nreason: {reason}\nverdict: {ver}\nM: {agg['M']:.6f}\n")
    report.update_outputs(report_dir, ledger_rows, run_sections)
    return out


def phase0(ctx, report_dir):
    print("sys.executable:", sys.executable)
    print("G1", {"train": len(ctx["train_df"]), "val": len(ctx["val_df"]), "unique_ik14": len(ctx["feats"].ids), "unimol_sha": sha256_file(UNIMOL_NPZ)})
    assert sha256_file(UNIMOL_NPZ) == UNIMOL_SHA
    assert len(ctx["feats"].ids) == 4016
    # G2: exact parity through new path, seed 0 only.
    cfg0 = dict(DEFAULT); cfg0.update({"encoder": "morgan", "seed": 0})
    rdir = report_dir / "phase0_parity"; rdir.mkdir(parents=True, exist_ok=True)
    sr = fit_seed(cfg0, ctx, rdir)
    mae = sr["val"]["mae"]; mse = sr["val"]["mse"]
    print("G2", {"best_epoch": sr["best_epoch"], "val_mae": mae, "val_mse": mse})
    assert sr["best_epoch"] == 40, sr["best_epoch"]
    assert abs(mae - 0.840590238571167) <= 1e-6, mae
    assert abs(mse - 1.2008908987045288) <= 1e-6, mse
    # G4: time one epoch each encoder.
    estimates = {}
    for enc in ["morgan", "unimol"]:
        cfg1 = dict(DEFAULT); cfg1.update({"encoder": enc, "seed": 0, "max_epochs": 1, "patience": 1})
        t0 = time.time(); fit_seed(cfg1, ctx, report_dir / f"phase0_time_{enc}"); dt = time.time() - t0
        estimates[enc] = dt
    per_config = max(estimates.values()) * 3 * 80  # conservative: 80 epochs/seed
    total = per_config * 35 / 3600
    print("G4", {"one_epoch_seconds": estimates, "estimated_hours": total})
    if total > 8:
        raise RuntimeError(f"estimated runtime exceeds 8h: {total:.2f}")
    print("DRY_RUN_TABLE")
    print(pd.DataFrame(dry_run_table()).to_string(index=False))


def main():
    torch.set_num_threads(4)
    report_dir = REPORT_DIR
    report_dir.mkdir(parents=True, exist_ok=True)
    train_df, val_df = load_train_val()
    feats, phys_scaler, u_scaler, bits, phys = prepare_features(train_df, val_df)
    ctx = {"train_df": train_df, "val_df": val_df, "feats": feats, "bits": bits, "phys": phys}
    val_rows = val_df[["document_key", "ik14", "genotype_label", "class", "pIC50", "unseen_compound"]].rename(columns={"genotype_label": "genotype", "pIC50": "y_true"})
    val_rows.to_csv(report_dir / "val_rows.csv", index=False)
    phase0(ctx, report_dir)

    ledger_rows, sections, runs = [], [], []
    inc = None; non_improved = 0; run_n = 1
    def next_id():
        nonlocal run_n
        rid = f"R{run_n:02d}"; run_n += 1; return rid

    # S1 fixed references.
    r01_cfg = dict(DEFAULT); r01_cfg.update({"encoder": "morgan", "seeds": SEEDS})
    r01 = run_config(next_id(), r01_cfg, ctx, report_dir, ledger_rows, sections, None, None, "Morgan reference", "S1")
    inc = r01; runs.append(r01)
    r02_cfg = dict(DEFAULT); r02_cfg.update({"encoder": "unimol", "seeds": SEEDS})
    r02 = run_config(next_id(), r02_cfg, ctx, report_dir, ledger_rows, sections, inc, r01["run_id"], "Uni-Mol reference", "S1")
    runs.append(r02)
    if r02["agg"]["M"] <= r01["agg"]["M"] + 0.015:
        if r02["agg"]["M"] < inc["agg"]["M"]:
            inc = r02
        track = "unimol"
    else:
        r03_cfg = dict(r02_cfg); r03_cfg["input_dropout"] = 0.0
        r03 = run_config(next_id(), r03_cfg, ctx, report_dir, ledger_rows, sections, r02, r02["run_id"], "Uni-Mol input_dropout=0", "D1")
        runs.append(r03)
        cand = r03 if r03["agg"]["M"] < r02["agg"]["M"] else r02
        if cand["agg"]["M"] <= r01["agg"]["M"] + 0.015:
            inc = cand if cand["agg"]["M"] < inc["agg"]["M"] else inc; track = "unimol"
        else:
            r04_cfg = dict(r02_cfg); r04_cfg.update({"input_dropout": 0.4, "encoder_wd": 1e-3})
            r04 = run_config(next_id(), r04_cfg, ctx, report_dir, ledger_rows, sections, cand, cand["run_id"], "Uni-Mol input_dropout=0.4 wd=1e-3", "D1")
            runs.append(r04); track = "morgan"
    base = dict(inc["config"]); base = {**DEFAULT, **{k: v for k, v in base.items() if k in DEFAULT}}
    base["encoder"] = track
    # S1b/S2/S2b/S3/S4 compact conditional sequence with stop cap.
    moves = []
    moves.append(("he_normal", {"init": "he_normal"}, False))
    if inc["agg"]["J"] > 0.015:
        moves += [("lr=3e-4 patience=50", {"lr": 3e-4, "patience": 50}, False),
                  ("batch=128", {"batch": 128}, False), ("plateau", {"scheduler": "plateau"}, False)]
    else:
        moves += [("batch=128", {"batch": 128}, False)]
    moves += [("beta1=0.95", {"beta1": 0.95}, False), ("adam_l2 wd=1e-3", {"optimizer": "adam_l2", "encoder_wd": 1e-3}, False)]
    if inc["agg"]["regime"] == "OVERFIT":
        moves += [("encoder_wd=1e-2", {"encoder_wd": 1e-2}, False), ("dropout=0.3", {"head_dropout": 0.3}, False),
                  ("input_dropout regularize", {"input_dropout": 0.5 if track == "morgan" else 0.4}, False),
                  ("small encoder", {"widths": (128,), "d": 64}, False)]
    moves += [("Huber 1.0", {"loss": "huber", "huber_delta": 1.0}, False),
              ("paper offset", {"paper_offset": True, "paper_weight": 1.0}, False),
              ("delta penalty 0.1", {"lam": 0.1}, True), ("geno_dim=8", {"geno_dim": 8}, False)]
    promoted = []
    for move, delta, noninf in moves:
        if run_n > 25 or non_improved >= 6:
            break
        cfgm = dict(base); cfgm.update(delta); cfgm["seeds"] = SEEDS
        res = run_config(next_id(), cfgm, ctx, report_dir, ledger_rows, sections, inc, inc["run_id"], move, "tree", noninf)
        runs.append(res)
        if res["verdict"] == "IMPROVED":
            inc = res; base.update(delta); promoted.append(delta); non_improved = 0
        else:
            non_improved += 1
    # S5 combo if promoted.
    if promoted and run_n <= 27:
        combo = dict(DEFAULT); combo.update({"encoder": track});
        for d in promoted: combo.update(d)
        combo["seeds"] = SEEDS
        res = run_config(next_id(), combo, ctx, report_dir, ledger_rows, sections, inc, inc["run_id"], "combo promoted", "S5")
        runs.append(res)
        if res["verdict"] == "IMPROVED": inc = res
    # S6 top2 and mirror seeds 3-7.
    top2 = sorted(runs, key=lambda x: x["agg"]["M"])[:2]
    for top in top2:
        cfgc = {**DEFAULT, **{k: v for k, v in top["config"].items() if k in DEFAULT}}
        cfgc["seeds"] = [3, 4, 5, 6, 7]
        run_config(next_id(), cfgc, ctx, report_dir, ledger_rows, sections, inc, top["run_id"], "confirm seeds 3-7", "S6")
    mirror = dict(DEFAULT); mirror.update({"encoder": "unimol" if inc["config"]["encoder"] == "morgan" else "morgan", "seeds": [3,4,5,6,7]})
    run_config(next_id(), mirror, ctx, report_dir, ledger_rows, sections, inc, inc["run_id"], "mirror encoder", "S6")
    print("DONE", report_dir)


if __name__ == "__main__":
    main()
