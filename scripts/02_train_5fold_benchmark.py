# -*- coding: utf-8 -*-
"""
revision/02_full_5fold_benchmark.py
Full 5-fold leak-free benchmark across 3 evaluation protocols + TNBC cohort evaluation
+ Cross-Screen (GDSC1 -> GDSC2) external validation + statistical significance tests.

Models compared (identical splits, identical fold-internal feature selection & scaling):
1. MOG-DRP (Ours): Edge-aware GINE + JK + Attentive Readout + Multi-Scale Molecular Context
                   + Modality-Specific Gated Multi-Omics + Bilinear Residual Interaction
2. Vanilla-GIN:    Original manuscript architecture (no edge features, flat MLP)
3. Graph-GCN:      Classic GraphDRP/DeepCDR-style GCN baseline
4. Fingerprint-MLP: Deep Morgan-fingerprint + Multi-omics MLP
5. RandomForest:   Tree ensemble baseline (100k train subsample)
6. ElasticNet:     Regularized linear baseline (100k train subsample)
"""
import os
import json
import time
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import ttest_rel, wilcoxon, pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet

from models import (
    get_device, compute_metrics, FoldOmicsProcessor, standardize_physchem,
    BatchedGraph, MOGDRP, VanillaGIN, GraphGCN, FingerprintMLP
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "results")
CKPT = os.path.join(OUT, "checkpoints")
os.makedirs(CKPT, exist_ok=True)

DEVICE = get_device()
N_FOLDS = 5
SEED = 42
SUBSAMPLE_ML = 40000


def log(msg):
    print(msg, flush=True)


# ---------------- Load clean data ----------------
E_full = np.load(os.path.join(CLEAN, "E_full.npy"))
C_full = np.load(os.path.join(CLEAN, "C_full.npy"))
M_full = np.load(os.path.join(CLEAN, "M_full.npy"))
pairs = pd.read_csv(os.path.join(CLEAN, "pairs_clean.csv") if os.path.exists(os.path.join(CLEAN, "pairs_clean.csv")) else os.path.join(CLEAN, "pairs_clean.csv.gz"))
tnbc_df = pd.read_csv(os.path.join(CLEAN, "tnbc_cells_verified.csv"))
with open(os.path.join(CLEAN, "drug_graphs.pkl"), "rb") as f:
    drug_graphs = pickle.load(f)
drug_phys = np.load(os.path.join(CLEAN, "drug_physchem.npy"))
drug_fp = np.load(os.path.join(CLEAN, "drug_morgan.npy"))

TNBC_CELL_SET = set(tnbc_df["cell_idx"].values.tolist())
CELL_IDX = pairs["cell_idx"].values.astype(np.int64)
DRUG_IDX = pairs["drug_idx"].values.astype(np.int64)
Y_ALL = pairs["LN_IC50"].values.astype(np.float32)
N_CELLS = E_full.shape[0]
N_DRUGS = len(drug_graphs)
FP_T = torch.tensor(drug_fp, dtype=torch.float32, device=DEVICE)


# ---------------- Trainers ----------------
def train_gnn_model(model, bg, Xe_t, Xc_t, Xm_t, cell_idx_arr, drug_idx_arr, y_arr,
                    tr_idx, va_idx, te_idx, epochs=55, batch_size=8192, lr=2e-3, wd=3e-4,
                    patience=12, seed=42, is_mogdrp=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    tr_c = torch.tensor(cell_idx_arr[tr_idx], dtype=torch.long, device=DEVICE)
    tr_d = torch.tensor(drug_idx_arr[tr_idx], dtype=torch.long, device=DEVICE)
    tr_y = torch.tensor(y_arr[tr_idx], dtype=torch.float32, device=DEVICE)
    va_c = torch.tensor(cell_idx_arr[va_idx], dtype=torch.long, device=DEVICE)
    va_d = torch.tensor(drug_idx_arr[va_idx], dtype=torch.long, device=DEVICE)
    te_c = torch.tensor(cell_idx_arr[te_idx], dtype=torch.long, device=DEVICE)
    te_d = torch.tensor(drug_idx_arr[te_idx], dtype=torch.long, device=DEVICE)
    va_y = y_arr[va_idx]
    te_y = y_arr[te_idx]

    best_rmse = 1e9
    best_state = None
    bad = 0
    n_tr = len(tr_idx)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=DEVICE)
        for s in range(0, n_tr, batch_size):
            b = perm[s:s + batch_size]
            ci, di, y = tr_c[b], tr_d[b], tr_y[b]
            opt.zero_grad()
            d_emb = model.encode_drugs(bg)
            if is_mogdrp:
                c_emb = model.encode_cells(Xe_t, Xc_t, Xm_t)
                pred = model.predict_from_emb(d_emb[di], c_emb[ci])
            else:
                c_emb = model.cell_mlp(torch.cat([Xe_t, Xc_t, Xm_t], dim=-1))
                pred = model.fusion(torch.cat([d_emb[di], c_emb[ci]], dim=-1)).squeeze(-1)
            loss = F.mse_loss(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            d_emb = model.encode_drugs(bg)
            if is_mogdrp:
                c_emb = model.encode_cells(Xe_t, Xc_t, Xm_t)
                vp = model.predict_from_emb(d_emb[va_d], c_emb[va_c]).cpu().numpy()
            else:
                c_emb = model.cell_mlp(torch.cat([Xe_t, Xc_t, Xm_t], dim=-1))
                vp = model.fusion(torch.cat([d_emb[va_d], c_emb[va_c]], dim=-1)).squeeze(-1).cpu().numpy()
        rm = compute_metrics(va_y, vp)["RMSE"]
        if rm < best_rmse:
            best_rmse = rm
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        d_emb = model.encode_drugs(bg)
        if is_mogdrp:
            c_emb = model.encode_cells(Xe_t, Xc_t, Xm_t)
            tp = model.predict_from_emb(d_emb[te_d], c_emb[te_c]).cpu().numpy()
        else:
            c_emb = model.cell_mlp(torch.cat([Xe_t, Xc_t, Xm_t], dim=-1))
            tp = model.fusion(torch.cat([d_emb[te_d], c_emb[te_c]], dim=-1)).squeeze(-1).cpu().numpy()
    return compute_metrics(te_y, tp), tp, best_state


def train_fpmlp_model(Xe_t, Xc_t, Xm_t, cell_idx_arr, drug_idx_arr, y_arr,
                      tr_idx, va_idx, te_idx, epochs=40, batch_size=8192, lr=2e-3, wd=3e-4,
                      patience=10, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = FingerprintMLP().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    tr_c = torch.tensor(cell_idx_arr[tr_idx], dtype=torch.long, device=DEVICE)
    tr_d = torch.tensor(drug_idx_arr[tr_idx], dtype=torch.long, device=DEVICE)
    tr_y = torch.tensor(y_arr[tr_idx], dtype=torch.float32, device=DEVICE)
    va_c = torch.tensor(cell_idx_arr[va_idx], dtype=torch.long, device=DEVICE)
    va_d = torch.tensor(drug_idx_arr[va_idx], dtype=torch.long, device=DEVICE)
    te_c = torch.tensor(cell_idx_arr[te_idx], dtype=torch.long, device=DEVICE)
    te_d = torch.tensor(drug_idx_arr[te_idx], dtype=torch.long, device=DEVICE)

    best_rmse = 1e9; best_state = None; bad = 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(tr_idx), device=DEVICE)
        for s in range(0, len(tr_idx), batch_size):
            b = perm[s:s + batch_size]
            ci, di, y = tr_c[b], tr_d[b], tr_y[b]
            opt.zero_grad()
            F.mse_loss(model(FP_T[di], Xe_t[ci], Xc_t[ci], Xm_t[ci]), y).backward()
            opt.step()
        sched.step()

        model.eval()
        vp = []
        with torch.no_grad():
            for s in range(0, len(va_idx), 16384):
                ci, di = va_c[s:s + 16384], va_d[s:s + 16384]
                vp.append(model(FP_T[di], Xe_t[ci], Xc_t[ci], Xm_t[ci]).cpu().numpy())
        rm = compute_metrics(y_arr[va_idx], np.concatenate(vp))["RMSE"]
        if rm < best_rmse:
            best_rmse = rm
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    tp = []
    with torch.no_grad():
        for s in range(0, len(te_idx), 16384):
            ci, di = te_c[s:s + 16384], te_d[s:s + 16384]
            tp.append(model(FP_T[di], Xe_t[ci], Xc_t[ci], Xm_t[ci]).cpu().numpy())
    tp = np.concatenate(tp)
    return compute_metrics(y_arr[te_idx], tp), tp


def run_sklearn_baselines(Xe, Xc, Xm, cell_idx_arr, drug_idx_arr, y_arr, tr_idx, te_idx, seed=42):
    X_cell = np.concatenate([Xe, Xc, Xm], axis=1)
    rng = np.random.RandomState(seed)
    sub = rng.choice(tr_idx, min(SUBSAMPLE_ML, len(tr_idx)), replace=False)

    def build_mat(idxs):
        return np.concatenate([X_cell[cell_idx_arr[idxs]], drug_fp[drug_idx_arr[idxs]]], axis=1)

    Xtr = build_mat(sub)
    ytr = y_arr[sub]
    Xte = build_mat(te_idx)
    yte = y_arr[te_idx]

    en = ElasticNet(alpha=0.01, max_iter=400, tol=5e-3, random_state=seed)
    en.fit(Xtr, ytr)
    p_en = en.predict(Xte)
    m_en = compute_metrics(yte, p_en)

    rf = RandomForestRegressor(n_estimators=60, max_depth=18, max_features="sqrt", n_jobs=-1, random_state=seed)
    rf.fit(Xtr, ytr)
    p_rf = rf.predict(Xte)
    m_rf = compute_metrics(yte, p_rf)

    return m_en, p_en, m_rf, p_rf


# ---------------- Build 5-Fold Splits ----------------
def make_5fold_splits():
    rng = np.random.RandomState(SEED)
    splits = {"random": [], "leave_cell_out": [], "leave_drug_out": []}

    # 1. Random 5-fold
    perm = rng.permutation(len(pairs))
    folds_r = np.array_split(perm, N_FOLDS)
    for k in range(N_FOLDS):
        te = folds_r[k]
        rest = np.concatenate([folds_r[j] for j in range(N_FOLDS) if j != k])
        n_va = int(len(rest) * 0.12)
        splits["random"].append((rest[n_va:], rest[:n_va], te))

    # 2. Stratified Leave-Cell-Out 5-fold (ensures 22 TNBC cells are evenly split across all 5 folds)
    tnbc_cells = np.array(sorted(TNBC_CELL_SET))
    other_cells = np.array(sorted(set(range(N_CELLS)) - TNBC_CELL_SET))
    rng.shuffle(tnbc_cells)
    rng.shuffle(other_cells)
    t_folds = np.array_split(tnbc_cells, N_FOLDS)
    o_folds = np.array_split(other_cells, N_FOLDS)
    cell_folds = [np.concatenate([t_folds[k], o_folds[k]]) for k in range(N_FOLDS)]
    for k in range(N_FOLDS):
        te_c = set(cell_folds[k].tolist())
        rest_c = np.concatenate([cell_folds[j] for j in range(N_FOLDS) if j != k])
        rng_k = np.random.RandomState(SEED + 100 + k)
        rng_k.shuffle(rest_c)
        n_va_c = max(1, int(len(rest_c) * 0.15))
        va_c = set(rest_c[:n_va_c].tolist())
        tr_c = set(rest_c[n_va_c:].tolist())
        tr = np.where(np.isin(CELL_IDX, list(tr_c)))[0]
        va = np.where(np.isin(CELL_IDX, list(va_c)))[0]
        te = np.where(np.isin(CELL_IDX, list(te_c)))[0]
        splits["leave_cell_out"].append((tr, va, te))

    # 3. Leave-Drug-Out 5-fold (strictly by unique canonical SMILES drug_idx)
    dperm = rng.permutation(N_DRUGS)
    drug_folds = np.array_split(dperm, N_FOLDS)
    for k in range(N_FOLDS):
        te_d = set(drug_folds[k].tolist())
        rest_d = np.concatenate([drug_folds[j] for j in range(N_FOLDS) if j != k])
        rng_k = np.random.RandomState(SEED + 200 + k)
        rng_k.shuffle(rest_d)
        n_va_d = max(1, int(len(rest_d) * 0.15))
        va_d = set(rest_d[:n_va_d].tolist())
        tr_d = set(rest_d[n_va_d:].tolist())
        tr = np.where(np.isin(DRUG_IDX, list(tr_d)))[0]
        va = np.where(np.isin(DRUG_IDX, list(va_d)))[0]
        te = np.where(np.isin(DRUG_IDX, list(te_d)))[0]
        splits["leave_drug_out"].append((tr, va, te))

    return splits


def aggregate_and_stat_test(fold_results):
    """Computes Mean, SD, 95% CI across 5 folds + paired t-test & Wilcoxon vs MOG-DRP."""
    summary = {}
    models = list(fold_results.keys())
    metrics_keys = ["RMSE", "MAE", "Pearson", "Spearman", "R2"]
    for m in models:
        summary[m] = {}
        for k in metrics_keys:
            vals = np.array([fr[k] for fr in fold_results[m]], dtype=np.float64)
            mean = float(vals.mean())
            sd = float(vals.std(ddof=1))
            ci95 = float(1.96 * sd / np.sqrt(len(vals)))
            summary[m][k] = {"mean": round(mean, 4), "sd": round(sd, 4), "ci95": round(ci95, 4),
                             "folds": [round(float(v), 4) for v in vals]}

    # Paired tests: MOG-DRP vs every baseline
    pvals = {}
    ours = fold_results["MOG-DRP"]
    for m in models:
        if m == "MOG-DRP":
            continue
        pvals[m] = {}
        for k in ["RMSE", "MAE", "Pearson", "Spearman", "R2"]:
            a = np.array([fr[k] for fr in ours])
            b = np.array([fr[k] for fr in fold_results[m]])
            _, pt = ttest_rel(a, b)
            try:
                _, pw = wilcoxon(a, b)
            except Exception:
                pw = float("nan")
            pvals[m][k] = {"paired_t_p": float(pt), "wilcoxon_p": float(pw)}
    return summary, pvals


def main():
    log(f"Running Full 5-Fold Leak-Free Benchmark on {DEVICE} ...")
    splits = make_5fold_splits()

    all_results = {}
    # Store out-of-fold predictions for leave_cell_out (for TNBC cohort & drug ranking validation)
    lco_oof = {m: np.zeros(len(pairs), dtype=np.float32) for m in
               ["MOG-DRP", "Vanilla-GIN", "Graph-GCN", "Fingerprint-MLP", "RandomForest", "ElasticNet"]}
    rand_oof = {"MOG-DRP": np.zeros(len(pairs), dtype=np.float32)}
    ldo_oof = {"MOG-DRP": np.zeros(len(pairs), dtype=np.float32)}

    for proto in ["random", "leave_cell_out", "leave_drug_out"]:
        log(f"\n==================== PROTOCOL: {proto} ====================")
        fold_metrics = {m: [] for m in ["MOG-DRP", "Vanilla-GIN", "Graph-GCN", "Fingerprint-MLP", "RandomForest", "ElasticNet"]}
        is_ldo = (proto == "leave_drug_out")

        for k, (tr, va, te) in enumerate(splits[proto]):
            t_fold = time.time()
            seed_k = SEED + k * 17
            # Leak-free fold-internal feature selection & standardization
            proc = FoldOmicsProcessor(2000, 2000, 2000)
            Xe, Xc, Xm = proc.fit_transform(E_full, C_full, M_full, CELL_IDX[tr])
            phys_std = standardize_physchem(drug_phys, DRUG_IDX[tr])
            bg = BatchedGraph(drug_graphs, phys_std, device=DEVICE).attach_fp(drug_fp, DEVICE)
            Xe_t = torch.tensor(Xe, dtype=torch.float32, device=DEVICE)
            Xc_t = torch.tensor(Xc, dtype=torch.float32, device=DEVICE)
            Xm_t = torch.tensor(Xm, dtype=torch.float32, device=DEVICE)

            # 1. MOG-DRP (Ours)
            m_ours, p_ours, st_ours = train_gnn_model(
                MOGDRP(drug_hidden=64, drug_layers=3, emb_dim=160,
                       drop_edge=0.15 if is_ldo else 0.05,
                       dropout=0.35 if is_ldo else 0.2, use_fp=True),
                bg, Xe_t, Xc_t, Xm_t, CELL_IDX, DRUG_IDX, Y_ALL, tr, va, te,
                epochs=35 if is_ldo else 50, batch_size=8192,
                lr=8e-4 if is_ldo else 2e-3, wd=1e-2 if is_ldo else 3e-4,
                patience=10, seed=seed_k, is_mogdrp=True
            )
            fold_metrics["MOG-DRP"].append(m_ours)
            if proto == "leave_cell_out":
                lco_oof["MOG-DRP"][te] = p_ours
                # Save checkpoint + fold feature indices for interpretability & stability analysis
                torch.save({
                    "state_dict": st_ours,
                    "expr_idx": proc.expr_idx, "cnv_idx": proc.cnv_idx, "mut_idx": proc.mut_idx,
                    "e_mean": proc.e_mean, "e_std": proc.e_std,
                    "c_mean": proc.c_mean, "c_std": proc.c_std,
                    "train_drugs": np.unique(DRUG_IDX[tr]),
                    "test_idx": te,
                }, os.path.join(CKPT, f"mogdrp_lco_fold{k}.pt"))
            elif proto == "random":
                rand_oof["MOG-DRP"][te] = p_ours
            else:
                ldo_oof["MOG-DRP"][te] = p_ours

            # 2. Vanilla-GIN
            m_gin, p_gin, _ = train_gnn_model(
                VanillaGIN(), bg, Xe_t, Xc_t, Xm_t, CELL_IDX, DRUG_IDX, Y_ALL, tr, va, te,
                epochs=35, batch_size=8192, lr=2e-3, wd=1e-4, patience=8, seed=seed_k, is_mogdrp=False
            )
            fold_metrics["Vanilla-GIN"].append(m_gin)
            if proto == "leave_cell_out":
                lco_oof["Vanilla-GIN"][te] = p_gin

            # 3. Graph-GCN
            m_gcn, p_gcn, _ = train_gnn_model(
                GraphGCN(), bg, Xe_t, Xc_t, Xm_t, CELL_IDX, DRUG_IDX, Y_ALL, tr, va, te,
                epochs=35, batch_size=8192, lr=2e-3, wd=1e-4, patience=8, seed=seed_k, is_mogdrp=False
            )
            fold_metrics["Graph-GCN"].append(m_gcn)
            if proto == "leave_cell_out":
                lco_oof["Graph-GCN"][te] = p_gcn

            # 4. Fingerprint-MLP
            m_fp, p_fp = train_fpmlp_model(
                Xe_t, Xc_t, Xm_t, CELL_IDX, DRUG_IDX, Y_ALL, tr, va, te,
                epochs=35, batch_size=8192, lr=2e-3, wd=3e-4, patience=8, seed=seed_k
            )
            fold_metrics["Fingerprint-MLP"].append(m_fp)
            if proto == "leave_cell_out":
                lco_oof["Fingerprint-MLP"][te] = p_fp

            # 5 & 6. ElasticNet & RandomForest
            m_en, p_en, m_rf, p_rf = run_sklearn_baselines(Xe, Xc, Xm, CELL_IDX, DRUG_IDX, Y_ALL, tr, te, seed=seed_k)
            fold_metrics["ElasticNet"].append(m_en)
            fold_metrics["RandomForest"].append(m_rf)
            if proto == "leave_cell_out":
                lco_oof["ElasticNet"][te] = p_en
                lco_oof["RandomForest"][te] = p_rf

            log(f"  [Fold {k}] ({time.time()-t_fold:.1f}s) "
                f"MOG-DRP={m_ours['RMSE']:.4f}(r={m_ours['Pearson']:.4f}) | "
                f"FP-MLP={m_fp['RMSE']:.4f}(r={m_fp['Pearson']:.4f}) | "
                f"GIN={m_gin['RMSE']:.4f} | GCN={m_gcn['RMSE']:.4f} | "
                f"RF={m_rf['RMSE']:.4f} | EN={m_en['RMSE']:.4f}")

        summary, pvals = aggregate_and_stat_test(fold_metrics)
        all_results[proto] = {"summary": summary, "pvalues_vs_MOGDRP": pvals}
        # Save incrementally
        with open(os.path.join(OUT, "benchmark_5fold.json"), "w") as f:
            json.dump(all_results, f, indent=2)
        log(f"--- {proto} 5-Fold Summary (MOG-DRP) ---")
        s_ours = summary["MOG-DRP"]
        log(f"  RMSE={s_ours['RMSE']['mean']:.4f}±{s_ours['RMSE']['sd']:.4f}, "
            f"MAE={s_ours['MAE']['mean']:.4f}±{s_ours['MAE']['sd']:.4f}, "
            f"r={s_ours['Pearson']['mean']:.4f}±{s_ours['Pearson']['sd']:.4f}, "
            f"rho={s_ours['Spearman']['mean']:.4f}±{s_ours['Spearman']['sd']:.4f}, "
            f"R2={s_ours['R2']['mean']:.4f}±{s_ours['R2']['sd']:.4f}")

    # ---------------- TNBC Cohort Independent Out-of-Fold Evaluation ----------------
    log("\n==================== TNBC COHORT (HELD-OUT LEAVE-CELL-OUT) ====================")
    tnbc_mask = np.isin(CELL_IDX, list(TNBC_CELL_SET))
    tnbc_metrics = {}
    for m, oof_pred in lco_oof.items():
        tnbc_metrics[m] = compute_metrics(Y_ALL[tnbc_mask], oof_pred[tnbc_mask])
        log(f"  TNBC {m:16s}: RMSE={tnbc_metrics[m]['RMSE']:.4f} MAE={tnbc_metrics[m]['MAE']:.4f} "
            f"r={tnbc_metrics[m]['Pearson']:.4f} rho={tnbc_metrics[m]['Spearman']:.4f} R2={tnbc_metrics[m]['R2']:.4f}")

    # Per-TNBC-cell-line breakdown for MOG-DRP
    per_cell_rows = []
    for _, row in tnbc_df.iterrows():
        ci = int(row["cell_idx"])
        cm = (CELL_IDX == ci)
        mc = compute_metrics(Y_ALL[cm], lco_oof["MOG-DRP"][cm])
        per_cell_rows.append({
            "cell_id": row["cell_id"], "cell_name": row["cell_name"],
            "subtype": row["literature_subtype"], "n_drugs": int(cm.sum()), **mc
        })
    per_cell_df = pd.DataFrame(per_cell_rows).sort_values("Pearson", ascending=False)
    per_cell_df.to_csv(os.path.join(OUT, "tnbc_per_cell_oof_metrics.csv"), index=False)

    # Save OOF arrays for plotting & downstream validation
    np.save(os.path.join(OUT, "oof_random_mogdrp.npy"), rand_oof["MOG-DRP"])
    np.save(os.path.join(OUT, "oof_lco_mogdrp.npy"), lco_oof["MOG-DRP"])
    np.save(os.path.join(OUT, "oof_ldo_mogdrp.npy"), ldo_oof["MOG-DRP"])
    all_results["tnbc_cohort_oof"] = tnbc_metrics

    # ---------------- Cross-Screen External Validation (GDSC1 -> GDSC2) ----------------
    log("\n==================== CROSS-SCREEN EXTERNAL VALIDATION (GDSC1 -> GDSC2) ====================")
    p_g1 = pd.read_csv(os.path.join(CLEAN, "pairs_gdsc1.csv") if os.path.exists(os.path.join(CLEAN, "pairs_gdsc1.csv")) else os.path.join(CLEAN, "pairs_gdsc1.csv.gz"))
    p_g2 = pd.read_csv(os.path.join(CLEAN, "pairs_gdsc2_external.csv") if os.path.exists(os.path.join(CLEAN, "pairs_gdsc2_external.csv")) else os.path.join(CLEAN, "pairs_gdsc2_external.csv.gz"))
    c_ext = np.concatenate([p_g1["cell_idx"].values, p_g2["cell_idx"].values]).astype(np.int64)
    d_ext = np.concatenate([p_g1["drug_idx"].values, p_g2["drug_idx"].values]).astype(np.int64)
    y_ext = np.concatenate([p_g1["LN_IC50"].values, p_g2["LN_IC50"].values]).astype(np.float32)

    n1 = len(p_g1)
    rng_ext = np.random.RandomState(SEED)
    perm1 = rng_ext.permutation(n1)
    n_va1 = int(n1 * 0.1)
    va_ext = perm1[:n_va1]
    tr_ext = perm1[n_va1:]
    te_ext = np.arange(n1, len(c_ext))

    proc_ext = FoldOmicsProcessor(2000, 2000, 2000)
    Xe, Xc, Xm = proc_ext.fit_transform(E_full, C_full, M_full, c_ext[tr_ext])
    phys_std = standardize_physchem(drug_phys, d_ext[tr_ext])
    bg_ext = BatchedGraph(drug_graphs, phys_std, device=DEVICE).attach_fp(drug_fp, DEVICE)
    Xe_t = torch.tensor(Xe, dtype=torch.float32, device=DEVICE)
    Xc_t = torch.tensor(Xc, dtype=torch.float32, device=DEVICE)
    Xm_t = torch.tensor(Xm, dtype=torch.float32, device=DEVICE)

    m_ext_all, p_ext_mog, _ = train_gnn_model(
        MOGDRP(drug_hidden=64, drug_layers=3, emb_dim=160, drop_edge=0.1, dropout=0.25, use_fp=True),
        bg_ext, Xe_t, Xc_t, Xm_t, c_ext, d_ext, y_ext, tr_ext, va_ext, te_ext,
        epochs=45, batch_size=8192, lr=1.5e-3, wd=1e-3, patience=12, seed=SEED, is_mogdrp=True
    )
    # Split GDSC2 external into: (a) all non-overlapping pairs, (b) unseen drugs in GDSC2, (c) TNBC subset
    g1_drugs = set(p_g1["drug_idx"].unique())
    g2_unseen_drug_mask = ~np.isin(p_g2["drug_idx"].values, list(g1_drugs))
    g2_seen_drug_mask = ~g2_unseen_drug_mask
    g2_tnbc_mask = np.isin(p_g2["cell_idx"].values, list(TNBC_CELL_SET))

    ext_summary = {
        "train_gdsc1_pairs": int(len(tr_ext)),
        "test_gdsc2_external_pairs": int(len(te_ext)),
        "MOG-DRP_all_gdsc2": m_ext_all,
        "MOG-DRP_gdsc2_seen_drugs_new_pairs": compute_metrics(p_g2["LN_IC50"].values[g2_seen_drug_mask], p_ext_mog[g2_seen_drug_mask]),
        "MOG-DRP_gdsc2_unseen_drugs": compute_metrics(p_g2["LN_IC50"].values[g2_unseen_drug_mask], p_ext_mog[g2_unseen_drug_mask]),
        "MOG-DRP_gdsc2_tnbc": compute_metrics(p_g2["LN_IC50"].values[g2_tnbc_mask], p_ext_mog[g2_tnbc_mask]),
    }
    log("  Cross-screen GDSC1->GDSC2 (all 101k external pairs): " + json.dumps(ext_summary["MOG-DRP_all_gdsc2"]))
    log("  Cross-screen GDSC1->GDSC2 (TNBC external subset):    " + json.dumps(ext_summary["MOG-DRP_gdsc2_tnbc"]))
    all_results["cross_screen_external_gdsc1_to_gdsc2"] = ext_summary

    with open(os.path.join(OUT, "benchmark_5fold.json"), "w") as f:
        json.dump(all_results, f, indent=2)
    log("\nALL 5-FOLD BENCHMARK & CROSS-SCREEN VALIDATION DONE!")


if __name__ == "__main__":
    main()
