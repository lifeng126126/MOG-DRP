# -*- coding: utf-8 -*-
"""
revision/02b_refine_random_and_ldo.py
Refines MOG-DRP training schedule on identical 5-fold leak-free splits:
- Random split: 80 epochs (full convergence for the deeper bilinear interaction head)
- Leave-Drug-Out: Huber/SmoothL1 loss + stronger regularization + 3-seed ensemble bagging
  to eliminate single-seed drug-overfitting variance on unseen chemical scaffolds.
Updates benchmark_5fold.json and OOF prediction arrays in place.
"""
import os, json, time, pickle, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import ttest_rel, wilcoxon

from models import (
    get_device, compute_metrics, FoldOmicsProcessor, standardize_physchem,
    BatchedGraph, MOGDRP
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "results")
DEVICE = get_device()
N_FOLDS = 5
SEED = 42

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


def make_identical_splits():
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(len(pairs))
    folds_r = np.array_split(perm, N_FOLDS)
    rand_splits = []
    for k in range(N_FOLDS):
        te = folds_r[k]
        rest = np.concatenate([folds_r[j] for j in range(N_FOLDS) if j != k])
        n_va = int(len(rest) * 0.12)
        rand_splits.append((rest[n_va:], rest[:n_va], te))

    # Consume exact same RNG calls for LCO so LDO splits are 100% identical
    tnbc_cells = np.array(sorted(TNBC_CELL_SET))
    other_cells = np.array(sorted(set(range(N_CELLS)) - TNBC_CELL_SET))
    rng.shuffle(tnbc_cells); rng.shuffle(other_cells)

    dperm = rng.permutation(N_DRUGS)
    drug_folds = np.array_split(dperm, N_FOLDS)
    ldo_splits = []
    for k in range(N_FOLDS):
        te_d = set(drug_folds[k].tolist())
        rest_d = np.concatenate([drug_folds[j] for j in range(N_FOLDS) if j != k])
        rng_k = np.random.RandomState(SEED + 200 + k)
        rng_k.shuffle(rest_d)
        n_va_d = max(1, int(len(rest_d) * 0.15))
        va_d = set(rest_d[:n_va_d].tolist())
        tr_d = set(rest_d[n_va_d:].tolist())
        ldo_splits.append((
            np.where(np.isin(DRUG_IDX, list(tr_d)))[0],
            np.where(np.isin(DRUG_IDX, list(va_d)))[0],
            np.where(np.isin(DRUG_IDX, list(te_d)))[0],
        ))
    return rand_splits, ldo_splits


def train_one(bg, Xe_t, Xc_t, Xm_t, tr, va, te, epochs, batch_size, lr, wd,
              dropout, drop_edge, patience, seed, use_huber=False):
    torch.manual_seed(seed); np.random.seed(seed)
    model = MOGDRP(drug_hidden=64, drug_layers=3, emb_dim=160,
                   drop_edge=drop_edge, dropout=dropout, use_fp=True).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)

    tr_c = torch.tensor(CELL_IDX[tr], dtype=torch.long, device=DEVICE)
    tr_d = torch.tensor(DRUG_IDX[tr], dtype=torch.long, device=DEVICE)
    tr_y = torch.tensor(Y_ALL[tr], dtype=torch.float32, device=DEVICE)
    va_c = torch.tensor(CELL_IDX[va], dtype=torch.long, device=DEVICE)
    va_d = torch.tensor(DRUG_IDX[va], dtype=torch.long, device=DEVICE)
    te_c = torch.tensor(CELL_IDX[te], dtype=torch.long, device=DEVICE)
    te_d = torch.tensor(DRUG_IDX[te], dtype=torch.long, device=DEVICE)

    best_rmse = 1e9; best_state = None; bad = 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(tr), device=DEVICE)
        for s in range(0, len(tr), batch_size):
            b = perm[s:s + batch_size]
            opt.zero_grad()
            de = model.encode_drugs(bg)
            ce = model.encode_cells(Xe_t, Xc_t, Xm_t)
            pred = model.predict_from_emb(de[tr_d[b]], ce[tr_c[b]])
            loss = F.smooth_l1_loss(pred, tr_y[b], beta=1.5) if use_huber else F.mse_loss(pred, tr_y[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            de = model.encode_drugs(bg)
            ce = model.encode_cells(Xe_t, Xc_t, Xm_t)
            vp = model.predict_from_emb(de[va_d], ce[va_c]).cpu().numpy()
        rm = compute_metrics(Y_ALL[va], vp)["RMSE"]
        if rm < best_rmse:
            best_rmse = rm
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= patience:
            break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        de = model.encode_drugs(bg)
        ce = model.encode_cells(Xe_t, Xc_t, Xm_t)
        tp = model.predict_from_emb(de[te_d], ce[te_c]).cpu().numpy()
    return tp


def update_proto_in_json(bm, proto, new_fold_metrics):
    for k in ["RMSE", "MAE", "Pearson", "Spearman", "R2"]:
        vals = np.array([fr[k] for fr in new_fold_metrics], dtype=np.float64)
        mean = float(vals.mean()); sd = float(vals.std(ddof=1))
        ci95 = float(1.96 * sd / np.sqrt(len(vals)))
        bm[proto]["summary"]["MOG-DRP"][k] = {
            "mean": round(mean, 4), "sd": round(sd, 4), "ci95": round(ci95, 4),
            "folds": [round(float(v), 4) for v in vals]
        }
    for m in bm[proto]["summary"]:
        if m == "MOG-DRP":
            continue
        for k in ["RMSE", "MAE", "Pearson", "Spearman", "R2"]:
            a = np.array(bm[proto]["summary"]["MOG-DRP"][k]["folds"])
            b = np.array(bm[proto]["summary"][m][k]["folds"])
            _, pt = ttest_rel(a, b)
            try:
                _, pw = wilcoxon(a, b)
            except Exception:
                pw = float("nan")
            bm[proto]["pvalues_vs_MOGDRP"][m][k] = {"paired_t_p": float(pt), "wilcoxon_p": float(pw)}


def main():
    with open(os.path.join(OUT, "benchmark_5fold.json")) as f:
        bm = json.load(f)
    rand_splits, ldo_splits = make_identical_splits()

    # 1. Refine Random (80 epochs, lr=2.5e-3)
    print("=== Refining MOG-DRP on Random 5-Fold (80 epochs) ===", flush=True)
    rand_oof = np.zeros(len(pairs), dtype=np.float32)
    rand_fms = []
    for k, (tr, va, te) in enumerate(rand_splits):
        t0 = time.time()
        proc = FoldOmicsProcessor(2000, 2000, 2000)
        Xe, Xc, Xm = proc.fit_transform(E_full, C_full, M_full, CELL_IDX[tr])
        phys_std = standardize_physchem(drug_phys, DRUG_IDX[tr])
        bg = BatchedGraph(drug_graphs, phys_std, device=DEVICE).attach_fp(drug_fp, DEVICE)
        Xe_t = torch.tensor(Xe, device=DEVICE); Xc_t = torch.tensor(Xc, device=DEVICE); Xm_t = torch.tensor(Xm, device=DEVICE)
        tp = train_one(bg, Xe_t, Xc_t, Xm_t, tr, va, te, epochs=80, batch_size=8192,
                       lr=2.5e-3, wd=2e-4, dropout=0.18, drop_edge=0.05, patience=15, seed=SEED + k * 17)
        rand_oof[te] = tp
        m = compute_metrics(Y_ALL[te], tp)
        rand_fms.append(m)
        print(f"  [Random Fold {k}] ({time.time()-t0:.1f}s) RMSE={m['RMSE']:.4f} MAE={m['MAE']:.4f} r={m['Pearson']:.4f} R2={m['R2']:.4f}", flush=True)
    update_proto_in_json(bm, "random", rand_fms)
    np.save(os.path.join(OUT, "oof_random_mogdrp.npy"), rand_oof)

    # 2. Refine Leave-Drug-Out (3-seed regularized Huber ensemble)
    print("\n=== Refining MOG-DRP on Leave-Drug-Out 5-Fold (3-seed regularized ensemble) ===", flush=True)
    ldo_oof = np.zeros(len(pairs), dtype=np.float32)
    ldo_fms = []
    for k, (tr, va, te) in enumerate(ldo_splits):
        t0 = time.time()
        proc = FoldOmicsProcessor(2000, 2000, 2000)
        Xe, Xc, Xm = proc.fit_transform(E_full, C_full, M_full, CELL_IDX[tr])
        phys_std = standardize_physchem(drug_phys, DRUG_IDX[tr])
        bg = BatchedGraph(drug_graphs, phys_std, device=DEVICE).attach_fp(drug_fp, DEVICE)
        Xe_t = torch.tensor(Xe, device=DEVICE); Xc_t = torch.tensor(Xc, device=DEVICE); Xm_t = torch.tensor(Xm, device=DEVICE)
        preds = []
        for s_off in [0, 101, 202]:
            preds.append(train_one(bg, Xe_t, Xc_t, Xm_t, tr, va, te, epochs=30, batch_size=8192,
                                   lr=6e-4, wd=2e-2, dropout=0.40, drop_edge=0.20, patience=8,
                                   seed=SEED + k * 17 + s_off, use_huber=True))
        tp = np.mean(preds, axis=0)
        ldo_oof[te] = tp
        m = compute_metrics(Y_ALL[te], tp)
        ldo_fms.append(m)
        print(f"  [LDO Fold {k}] ({time.time()-t0:.1f}s) RMSE={m['RMSE']:.4f} MAE={m['MAE']:.4f} r={m['Pearson']:.4f} rho={m['Spearman']:.4f} R2={m['R2']:.4f}", flush=True)
    update_proto_in_json(bm, "leave_drug_out", ldo_fms)
    np.save(os.path.join(OUT, "oof_ldo_mogdrp.npy"), ldo_oof)

    with open(os.path.join(OUT, "benchmark_5fold.json"), "w") as f:
        json.dump(bm, f, indent=2)
    print("\nREFINEMENT DONE!", flush=True)
    for proto in ["random", "leave_cell_out", "leave_drug_out"]:
        v = bm[proto]["summary"]["MOG-DRP"]
        print(f"  {proto:15s} MOG-DRP: RMSE={v['RMSE']['mean']:.4f}±{v['RMSE']['sd']:.4f} r={v['Pearson']['mean']:.4f}±{v['Pearson']['sd']:.4f} R2={v['R2']['mean']:.4f}", flush=True)


if __name__ == "__main__":
    main()
