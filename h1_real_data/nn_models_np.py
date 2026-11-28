"""
Pure-numpy port of Srish's h3_selectivity/models/nn_models.py encoder + gated
head architecture (DeepMorganPhyschemEncoder -> GatedHeadMLP, arm="class_delta"),
refit here on H1's own split, H1's own rule-based class map, and H1's own
genotype labels.

Why a port instead of using his code directly: this sandbox has neither
`torch` nor `rdkit` installed and has no network access to install them, so
his PyTorch module and his SMILES->physchem feature pipeline (features.py,
which needs rdkit) can't run here as-is. This reimplements the same
architecture by hand, extending the Adam-trained numpy MLP already used in
train_h1_pca_mlp.py, so it's runnable with what's already installed.

Two deliberate differences from his version:
  1. No physchem branch (7 molecular descriptors -> 16-d hidden branch).
     Computing those needs rdkit (MolWt, logP, TPSA, etc. from SMILES), which
     isn't available here. The bit branch (2048-bit Morgan fingerprint,
     width 256) is the dominant input by a wide margin, so this is a minor
     loss of signal, not a structural change -- swap it back in by running
     his original features.py wherever torch+rdkit are available, or by
     asking Srish to export the (N,7) physchem array alongside z_drug.
  2. Loss is plain MSE (matching the rest of this H1 codebase, and the MSE
     numbers already reported in h1_pca_mlp_results.json), not Huber. Easy to
     switch to Huber if we want exact parity with his loss curves later.

Architecture (arm="class_delta", matching his run_h1.py build_model call):
  DeepMorganEncoder:  bits(2048) --Linear+ReLU--> 256 --Linear+ReLU--> 128
                                  --Linear-->      128 = z_drug   (no physchem)
  GatedHeadMLP:  x = concat(z_drug(128), assay_onehot(3), geno_delta(16))
                 --Linear+ReLU+Dropout--> 64 --Linear+ReLU+Dropout--> 32
                 --Linear--> n_gates, then GATHER the column for this row's
                 class ("gate"); n_gates = 6 (her CLASS_BUCKETS) for the
                 real/random class-gated conditions, 1 for the no-class
                 condition. geno_delta is a zero-initialized, L2-penalized
                 per-genotype embedding (shrinks to the class baseline for
                 genotypes with little data) -- the "class_delta" arm.
"""
import numpy as np

BIT_DROPOUT = 0.2
HEAD_DROPOUT = 0.15
GENO_DIM = 16
ENC_WIDTHS = (256, 128)
D_EMBED = 128
HIDDEN_DIMS = (64, 32)


def relu(x):
    return np.maximum(x, 0.0)


def init_linear(rng, fan_in, fan_out):
    # He/Kaiming init, matching nn.init.kaiming_normal_(nonlinearity="relu")
    W = rng.standard_normal((fan_in, fan_out)) * np.sqrt(2.0 / fan_in)
    b = np.zeros(fan_out)
    return W, b


class EncoderGatedMLP:
    """One model instance = one seed. use_geno=False reproduces the D
    ("no-class") condition: single output head, no per-genotype embedding."""

    def __init__(self, seed, n_gates, use_geno, n_geno=0, n_bits=2048, n_assay=3,
                 enc_widths=ENC_WIDTHS, d_embed=D_EMBED, hidden_dims=HIDDEN_DIMS,
                 geno_dim=GENO_DIM, bit_dropout=BIT_DROPOUT, head_dropout=HEAD_DROPOUT):
        rng = np.random.default_rng(seed)
        self.n_gates = n_gates
        self.use_geno = use_geno
        self.n_geno = n_geno
        self.n_assay = n_assay
        self.d_embed = d_embed
        self.geno_dim = geno_dim
        self.bit_dropout = bit_dropout
        self.head_dropout = head_dropout

        # --- encoder params ---
        self.Wbit, self.bbit = init_linear(rng, n_bits, enc_widths[0])
        self.Wh1, self.bh1 = init_linear(rng, enc_widths[0], enc_widths[1])
        self.Wh2, self.bh2 = init_linear(rng, enc_widths[1], d_embed)
        self.encoder_params = ["Wbit", "bbit", "Wh1", "bh1", "Wh2", "bh2"]

        # --- geno delta embedding (zero-init, matches nn.init.zeros_) ---
        if use_geno:
            self.Wdelta = np.zeros((n_geno, geno_dim))
            rep_dim = geno_dim
        else:
            self.Wdelta = None
            rep_dim = 0

        # --- head params ---
        in_dim = d_embed + n_assay + rep_dim
        self.W1m, self.b1m = init_linear(rng, in_dim, hidden_dims[0])
        self.W2m, self.b2m = init_linear(rng, hidden_dims[0], hidden_dims[1])
        self.Wr, self.br = init_linear(rng, hidden_dims[1], n_gates)
        self.head_params = ["W1m", "b1m", "W2m", "b2m", "Wr", "br"]
        if use_geno:
            self.head_params.append("Wdelta")

        self.all_params = self.encoder_params + self.head_params

    def params(self):
        return {name: getattr(self, name) for name in self.all_params}

    def set_params(self, d):
        for name, val in d.items():
            setattr(self, name, val.copy())

    def forward(self, bits, assay_oh, geno_oh, gate_oh, rng=None, training=False):
        """bits:(B,2048) assay_oh:(B,n_assay) geno_oh:(B,n_geno) or None
        gate_oh:(B,n_gates). Returns (output(B,), cache dict)."""
        B = bits.shape[0]
        cache = {}

        # --- encoder ---
        if training:
            keep = 1.0 - self.bit_dropout
            mask_bit = (rng.random(bits.shape) < keep) / keep
            bits_d = bits * mask_bit
        else:
            bits_d = bits
        pre1 = bits_d @ self.Wbit + self.bbit
        b = relu(pre1)
        pre2 = b @ self.Wh1 + self.bh1
        h = relu(pre2)
        z = h @ self.Wh2 + self.bh2  # (B,128), no activation -- z_drug
        cache.update(bits_d=bits_d, pre1=pre1, b=b, pre2=pre2, h=h, z=z)

        # --- geno delta rep ---
        if self.use_geno:
            rep = geno_oh @ self.Wdelta  # (B,16)
            x = np.concatenate([z, assay_oh, rep], axis=1)
        else:
            rep = None
            x = np.concatenate([z, assay_oh], axis=1)
        cache["x"] = x

        # --- head MLP ---
        pre_m1 = x @ self.W1m + self.b1m
        m1 = relu(pre_m1)
        if training:
            keep = 1.0 - self.head_dropout
            mask1 = (rng.random(m1.shape) < keep) / keep
            m1_d = m1 * mask1
        else:
            mask1 = None
            m1_d = m1
        pre_m2 = m1_d @ self.W2m + self.b2m
        m2 = relu(pre_m2)
        if training:
            keep = 1.0 - self.head_dropout
            mask2 = (rng.random(m2.shape) < keep) / keep
            m2_d = m2 * mask2
        else:
            mask2 = None
            m2_d = m2
        logits = m2_d @ self.Wr + self.br  # (B,n_gates)
        output = np.sum(logits * gate_oh, axis=1)
        cache.update(pre_m1=pre_m1, m1=m1, mask1=mask1, m1_d=m1_d,
                     pre_m2=pre_m2, m2=m2, mask2=mask2, m2_d=m2_d,
                     logits=logits, gate_oh=gate_oh, geno_oh=geno_oh,
                     assay_oh=assay_oh)
        return output, cache

    def backward(self, d_output, cache):
        """d_output:(B,) already mean-scaled (i.e. dL/d(output_i) with the
        1/B factor baked in). Returns grad dict matching self.all_params."""
        grads = {}
        dlogits = d_output[:, None] * cache["gate_oh"]  # (B,n_gates)
        grads["Wr"] = cache["m2_d"].T @ dlogits
        grads["br"] = dlogits.sum(axis=0)
        dm2_d = dlogits @ self.Wr.T
        dm2 = dm2_d * cache["mask2"] if cache["mask2"] is not None else dm2_d
        dpre_m2 = dm2 * (cache["pre_m2"] > 0)
        grads["W2m"] = cache["m1_d"].T @ dpre_m2
        grads["b2m"] = dpre_m2.sum(axis=0)
        dm1_d = dpre_m2 @ self.W2m.T
        dm1 = dm1_d * cache["mask1"] if cache["mask1"] is not None else dm1_d
        dpre_m1 = dm1 * (cache["pre_m1"] > 0)
        grads["W1m"] = cache["x"].T @ dpre_m1
        grads["b1m"] = dpre_m1.sum(axis=0)
        dx = dpre_m1 @ self.W1m.T  # (B, 128+n_assay[+16])

        dz = dx[:, :self.d_embed]
        if self.use_geno:
            drep = dx[:, self.d_embed + cache["assay_oh"].shape[1]:]
            grads["Wdelta"] = cache["geno_oh"].T @ drep

        # --- encoder backward ---
        dWh2 = cache["h"].T @ dz
        dbh2 = dz.sum(axis=0)
        dh = dz @ self.Wh2.T
        dpre2 = dh * (cache["pre2"] > 0)
        dWh1 = cache["b"].T @ dpre2
        dbh1 = dpre2.sum(axis=0)
        db = dpre2 @ self.Wh1.T
        dpre1 = db * (cache["pre1"] > 0)
        dWbit = cache["bits_d"].T @ dpre1
        dbbit = dpre1.sum(axis=0)
        grads.update(Wh2=dWh2, bh2=dbh2, Wh1=dWh1, bh1=dbh1, Wbit=dWbit, bbit=dbbit)
        return grads

    def penalty(self):
        return float(np.sum(self.Wdelta ** 2)) if self.use_geno else 0.0

    def penalty_grad(self):
        return 2.0 * self.Wdelta if self.use_geno else None

    def predict_delta(self, bits_mut, assay_oh_mut, geno_oh_mut, gate_oh_mut,
                       bits_wt, assay_oh_wt, geno_oh_wt, gate_oh_wt):
        """Mirrors Srish's GatedHeadMLP.predict_delta: run the SAME encoder on
        the mutant-side and WT-side context for each pair, and return
        y_mut - y_wt (inference only -- the model was never trained on this
        objective, same caveat his version has)."""
        y_mut, _ = self.forward(bits_mut, assay_oh_mut, geno_oh_mut if self.use_geno else None,
                                 gate_oh_mut, training=False)
        y_wt, _ = self.forward(bits_wt, assay_oh_wt, geno_oh_wt if self.use_geno else None,
                                gate_oh_wt, training=False)
        return y_mut - y_wt


class AdamState:
    """Generic Adam over a dict of named numpy-array params. `wd_params` is
    the set of names (encoder-only, matching Srish's param-group split) that
    get decoupled weight decay; everything else gets none."""

    def __init__(self, params, wd_params, lr=1e-3, wd=1e-2):
        self.lr, self.wd = lr, wd
        self.wd_params = set(wd_params)
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.beta1, self.beta2, self.eps = 0.9, 0.999, 1e-8
        self.t = 0

    def step(self, model, grads):
        self.t += 1
        for k, g in grads.items():
            p = getattr(model, k)
            if k in self.wd_params:
                g = g + self.wd * p
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * (g ** 2)
            mhat = self.m[k] / (1 - self.beta1 ** self.t)
            vhat = self.v[k] / (1 - self.beta2 ** self.t)
            setattr(model, k, p - self.lr * mhat / (np.sqrt(vhat) + self.eps))


# --- shared-encoder delta (mutant-minus-WT) training -----------------------
# Run the SAME model on a mutant-side context and a WT-side context, take the
# difference, and backprop through both passes into the shared weights. This
# is what plain predict_delta (inference only, on a model trained on
# absolute pIC50) lacks -- these three functions let you actually train on
# the mutant-vs-WT gap directly. See train_delta_direct.py for the pipeline
# that uses this to fine-tune an H1-pretrained EncoderGatedMLP on H3 pairs.

def forward_delta(model, bits_mut, assay_mut, geno_mut, gate_mut,
                   bits_wt, assay_wt, geno_wt, gate_wt, rng=None, training=False):
    y_mut, cache_mut = model.forward(bits_mut, assay_mut, geno_mut if model.use_geno else None,
                                      gate_mut, rng=rng, training=training)
    y_wt, cache_wt = model.forward(bits_wt, assay_wt, geno_wt if model.use_geno else None,
                                    gate_wt, rng=rng, training=training)
    delta_pred = y_mut - y_wt
    return delta_pred, cache_mut, cache_wt


def backward_delta(model, d_delta, cache_mut, cache_wt):
    """d_delta: dL/d(delta_pred), already mean-scaled. Since
    delta = y_mut - y_wt, d_y_mut = d_delta and d_y_wt = -d_delta. Both
    passes share the same weights, so their gradients simply add."""
    grads_mut = model.backward(d_delta, cache_mut)
    grads_wt = model.backward(-d_delta, cache_wt)
    return {k: grads_mut[k] + grads_wt[k] for k in grads_mut}


def fine_tune_on_deltas(model, pairs_train, pairs_val, lr=1e-4, wd=1e-2, lam=0.05,
                         epochs=200, patience=20, batch=32, seed=0):
    """pairs_* are dicts of numpy arrays: bits_mut, assay_mut, geno_mut, gate_mut,
    bits_wt, assay_wt, geno_wt, gate_wt, delta (actual)."""
    rng = np.random.default_rng(seed + 2000)
    opt = AdamState(model.params(), wd_params=set(model.encoder_params), lr=lr, wd=wd)

    n = len(pairs_train["delta"])
    best_val, best_params, no_improve = np.inf, {k: v.copy() for k, v in model.params().items()}, 0

    def val_metrics():
        dp, _, _ = forward_delta(model, pairs_val["bits_mut"], pairs_val["assay_mut"],
                                  pairs_val["geno_mut"], pairs_val["gate_mut"],
                                  pairs_val["bits_wt"], pairs_val["assay_wt"],
                                  pairs_val["geno_wt"], pairs_val["gate_wt"], training=False)
        err = dp - pairs_val["delta"]
        mse = float(np.mean(err ** 2))
        pearson = float(np.corrcoef(dp, pairs_val["delta"])[0, 1]) if np.ptp(dp) > 0 else None
        return mse, pearson, dp

    for epoch in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch):
            bidx = order[start:start + batch]
            dp, cache_mut, cache_wt = forward_delta(
                model, pairs_train["bits_mut"][bidx], pairs_train["assay_mut"][bidx],
                pairs_train["geno_mut"][bidx], pairs_train["gate_mut"][bidx],
                pairs_train["bits_wt"][bidx], pairs_train["assay_wt"][bidx],
                pairs_train["geno_wt"][bidx], pairs_train["gate_wt"][bidx],
                rng=rng, training=True)
            err = dp - pairs_train["delta"][bidx]
            Bn = len(bidx)
            d_delta = 2.0 * err / Bn
            grads = backward_delta(model, d_delta, cache_mut, cache_wt)
            if model.use_geno:
                grads["Wdelta"] = grads["Wdelta"] + lam * model.penalty_grad()
            opt.step(model, grads)

        val_mse, val_pearson, _ = val_metrics()
        if val_mse < best_val - 1e-5:
            best_val, best_params, no_improve = val_mse, {k: v.copy() for k, v in model.params().items()}, 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.set_params(best_params)
    return model, best_val
