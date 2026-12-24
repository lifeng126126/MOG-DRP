# -*- coding: utf-8 -*-
"""
revision/models.py
Pure-PyTorch (MPS/CUDA/CPU compatible) molecular-graph GNN models & leak-free data utilities.

Includes:
- Leak-free fold-specific multi-omics feature selection & z-score normalization
- Pure-PyTorch scatter ops (zero PyG dependency, native Apple MPS acceleration)
- Models:
  1. MOGDRP (Ours): Edge-aware GINE + Residual + JK + Attentive Readout +
     Physicochemical context + Modality-specific Gated Multi-Omics + Bilinear Interaction
  2. VanillaGIN: Original manuscript baseline (no edge features, flat MLP)
  3. GraphGCN: Classic GraphDRP/DeepCDR-style GCN baseline (no edge features)
  4. FingerprintMLP: Morgan-fingerprint + Multi-omics deep MLP baseline
- Flexible ablation flags on MOGDRP (use_edge, use_physchem, use_attn_pool, use_bilinear,
  omics_mask=('expr','cnv','mut'))
"""
import os
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr, spearmanr


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    p = float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-12 else 0.0
    s = float(spearmanr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-12 else 0.0
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1.0 - ss_res / (ss_tot + 1e-12))
    return {"RMSE": rmse, "MAE": mae, "Pearson": p, "Spearman": s, "R2": r2}


# ---------------- Leak-free fold feature selector ----------------
class FoldOmicsProcessor:
    """Fits Top-K variance/frequency feature selection & z-score ONLY on training cell indices."""
    def __init__(self, n_expr=2000, n_cnv=2000, n_mut=2000):
        self.n_expr = n_expr
        self.n_cnv = n_cnv
        self.n_mut = n_mut

    def fit_transform(self, E_full, C_full, M_full, train_cell_indices):
        tr = np.unique(train_cell_indices)
        # Expression: top-N variance on train cells only
        e_var = E_full[tr].var(axis=0)
        self.expr_idx = np.argsort(-e_var)[:self.n_expr]
        E_sel = E_full[:, self.expr_idx]
        self.e_mean = E_sel[tr].mean(axis=0, keepdims=True)
        self.e_std = E_sel[tr].std(axis=0, keepdims=True)
        self.e_std[self.e_std < 1e-6] = 1.0
        X_expr = ((E_sel - self.e_mean) / self.e_std).astype(np.float32)

        # CNV: top-N variance on train cells only
        c_var = C_full[tr].var(axis=0)
        self.cnv_idx = np.argsort(-c_var)[:self.n_cnv]
        C_sel = C_full[:, self.cnv_idx]
        self.c_mean = C_sel[tr].mean(axis=0, keepdims=True)
        self.c_std = C_sel[tr].std(axis=0, keepdims=True)
        self.c_std[self.c_std < 1e-6] = 1.0
        X_cnv = ((C_sel - self.c_mean) / self.c_std).astype(np.float32)

        # Mutation: top-N frequency on train cells only
        m_cnt = M_full[tr].sum(axis=0)
        self.mut_idx = np.argsort(-m_cnt)[:self.n_mut]
        X_mut = M_full[:, self.mut_idx].astype(np.float32)

        return X_expr, X_cnv, X_mut


def standardize_physchem(physchem, train_drug_indices):
    tr = np.unique(train_drug_indices)
    m = physchem[tr].mean(axis=0, keepdims=True)
    s = physchem[tr].std(axis=0, keepdims=True)
    s[s < 1e-6] = 1.0
    return np.clip((physchem - m) / s, -5.0, 5.0).astype(np.float32)


# ---------------- Pure-PyTorch Batched Molecular Graph ----------------
class BatchedGraph:
    """Packs a list of molecular graphs into contiguous tensors for fast pure-PyTorch GNN."""
    def __init__(self, graphs, physchem=None, device=torch.device("cpu")):
        xs, eis, eas, batch = [], [], [], []
        offset = 0
        for g_idx, g in enumerate(graphs):
            x = g["x"]
            n = x.shape[0]
            xs.append(x)
            batch.append(np.full((n,), g_idx, dtype=np.int64))
            ei = g["edge_index"]
            ea = g["edge_attr"]
            if ei.shape[1] > 0:
                eis.append(ei + offset)
                eas.append(ea)
            offset += n

        self.x = torch.tensor(np.concatenate(xs, axis=0), dtype=torch.float32, device=device)
        self.edge_index = torch.tensor(np.concatenate(eis, axis=1), dtype=torch.long, device=device)
        self.edge_attr = torch.tensor(np.concatenate(eas, axis=0), dtype=torch.float32, device=device)
        self.batch = torch.tensor(np.concatenate(batch, axis=0), dtype=torch.long, device=device)
        self.num_graphs = len(graphs)
        self.num_nodes = self.x.shape[0]
        # Precompute node counts per graph for mean pooling
        counts = torch.zeros(self.num_graphs, dtype=torch.float32, device=device)
        counts.index_add_(0, self.batch, torch.ones(self.num_nodes, dtype=torch.float32, device=device))
        self.graph_counts = counts.clamp(min=1.0).unsqueeze(-1)
        # Precompute dense (num_graphs, max_atoms) index for native MPS max/softmax pooling
        max_atoms = max(g["x"].shape[0] for g in graphs)
        dense_idx = np.full((self.num_graphs, max_atoms), self.num_nodes, dtype=np.int64)
        dense_mask = np.zeros((self.num_graphs, max_atoms), dtype=np.bool_)
        cur = 0
        for gi, g in enumerate(graphs):
            n = g["x"].shape[0]
            dense_idx[gi, :n] = np.arange(cur, cur + n, dtype=np.int64)
            dense_mask[gi, :n] = True
            cur += n
        self.dense_idx = torch.tensor(dense_idx, dtype=torch.long, device=device)
        self.dense_mask = torch.tensor(dense_mask, dtype=torch.bool, device=device)
        # Precompute degree normalization for GCN
        deg = torch.zeros(self.num_nodes, dtype=torch.float32, device=device)
        deg.index_add_(0, self.edge_index[1], torch.ones(self.edge_index.shape[1], dtype=torch.float32, device=device))
        self.deg_inv_sqrt = (deg + 1.0).pow(-0.5)
        if physchem is not None:
            self.physchem = torch.tensor(physchem, dtype=torch.float32, device=device)
        else:
            self.physchem = None
        self.fp = None

    def attach_fp(self, fp_np, device):
        self.fp = torch.tensor(fp_np, dtype=torch.float32, device=device)
        return self


def scatter_sum(src, index, dim_size):
    out = torch.zeros((dim_size, src.size(1)), dtype=src.dtype, device=src.device)
    out.index_add_(0, index, src)
    return out


def scatter_mean(src, index, dim_size, counts=None):
    out = scatter_sum(src, index, dim_size)
    if counts is None:
        counts = torch.zeros((dim_size, 1), dtype=src.dtype, device=src.device)
        counts.index_add_(0, index, torch.ones((src.size(0), 1), dtype=src.dtype, device=src.device))
        counts = counts.clamp(min=1.0)
    return out / counts


def dense_max_pool(x, bg: BatchedGraph):
    """Native MPS/CUDA/CPU max pooling using precomputed dense index."""
    pad = torch.full((1, x.size(1)), -1e9, dtype=x.dtype, device=x.device)
    x_pad = torch.cat([x, pad], dim=0)
    gathered = x_pad[bg.dense_idx]  # (G, max_atoms, D)
    return gathered.max(dim=1).values


def dense_attn_pool(x, score_logits, bg: BatchedGraph):
    """Native MPS/CUDA/CPU differentiable attention pooling."""
    pad_s = torch.full((1, 1), -1e9, dtype=score_logits.dtype, device=score_logits.device)
    s_pad = torch.cat([score_logits, pad_s], dim=0)
    s_dense = s_pad[bg.dense_idx].squeeze(-1)  # (G, max_atoms)
    s_dense = s_dense.masked_fill(~bg.dense_mask, -1e9)
    alpha_dense = torch.softmax(s_dense, dim=1)  # (G, max_atoms)
    pad_x = torch.zeros((1, x.size(1)), dtype=x.dtype, device=x.device)
    x_pad = torch.cat([x, pad_x], dim=0)
    x_dense = x_pad[bg.dense_idx]  # (G, max_atoms, D)
    pooled = (x_dense * alpha_dense.unsqueeze(-1)).sum(dim=1)
    # Flatten valid alpha back to node order
    alpha_nodes = alpha_dense[bg.dense_mask]
    return pooled, alpha_nodes


# ---------------- GNN Layers ----------------
class EdgeGINELayer(nn.Module):
    """Edge-aware Graph Isomorphism Network (GINE) layer with LayerNorm (zero cross-graph BN leakage)."""
    def __init__(self, hidden_dim, edge_dim, use_edge=True, dropout=0.1):
        super().__init__()
        self.use_edge = use_edge
        self.eps = nn.Parameter(torch.zeros(1))
        if use_edge:
            self.edge_enc = nn.Linear(edge_dim, hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x, edge_index, edge_attr, drop_edge_p=0.0):
        src, dst = edge_index[0], edge_index[1]
        if self.training and drop_edge_p > 0.0:
            mask = torch.rand(src.size(0), device=src.device) > drop_edge_p
            src = src[mask]
            dst = dst[mask]
            ea = edge_attr[mask]
        else:
            ea = edge_attr

        msg = x[src]
        if self.use_edge:
            msg = F.relu(msg + self.edge_enc(ea))
        agg = scatter_sum(msg, dst, x.size(0))
        out = self.mlp((1.0 + self.eps) * x + agg)
        return self.norm(x + out)  # Residual connection


class GCNLayer(nn.Module):
    """Classic GCN layer (GraphDRP/DeepCDR baseline)."""
    def __init__(self, hidden_dim, dropout=0.1):
        super().__init__()
        self.lin = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index, deg_inv_sqrt):
        src, dst = edge_index[0], edge_index[1]
        norm_w = (deg_inv_sqrt[src] * deg_inv_sqrt[dst]).unsqueeze(-1)
        h = self.lin(x)
        agg = scatter_sum(h[src] * norm_w, dst, x.size(0))
        # Self loop
        self_w = (deg_inv_sqrt * deg_inv_sqrt).unsqueeze(-1)
        out = agg + h * self_w
        return F.relu(self.norm(self.drop(out)))


# ---------------- 1. Upgraded Model: MOG-DRP (Ours) ----------------
class MOGDRP(nn.Module):
    def __init__(
        self,
        node_dim=42,
        edge_dim=14,
        physchem_dim=16,
        fp_dim=1024,
        expr_dim=2000,
        cnv_dim=2000,
        mut_dim=2000,
        drug_hidden=64,
        drug_layers=3,
        emb_dim=160,
        dropout=0.2,
        drop_edge=0.05,
        use_edge=True,
        use_physchem=True,
        use_fp=True,
        use_attn_pool=True,
        use_bilinear=True,
        omics_modalities=("expr", "cnv", "mut"),
    ):
        super().__init__()
        self.use_edge = use_edge
        self.use_physchem = use_physchem
        self.use_fp = use_fp
        self.use_attn_pool = use_attn_pool
        self.use_bilinear = use_bilinear
        self.drop_edge = drop_edge
        self.omics_modalities = tuple(omics_modalities)

        # ---- Drug Encoder (Edge-aware GINE + JK + Attentive Readout + Multi-Scale Context) ----
        self.node_enc = nn.Sequential(
            nn.Linear(node_dim, drug_hidden),
            nn.LayerNorm(drug_hidden),
            nn.GELU(),
        )
        self.gnn_layers = nn.ModuleList([
            EdgeGINELayer(drug_hidden, edge_dim, use_edge=use_edge, dropout=0.1)
            for _ in range(drug_layers)
        ])
        jk_dim = drug_hidden * drug_layers
        if use_attn_pool:
            self.attn_gate = nn.Sequential(
                nn.Linear(jk_dim, drug_hidden),
                nn.Tanh(),
                nn.Linear(drug_hidden, 1),
            )
            pool_dim = jk_dim * 2  # attn + mean
        else:
            pool_dim = jk_dim * 2  # mean + max

        drug_in_dim = pool_dim
        if use_physchem:
            self.phys_enc = nn.Sequential(
                nn.Linear(physchem_dim, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, 64),
                nn.LayerNorm(64),
                nn.GELU(),
            )
            drug_in_dim += 64
        if use_fp:
            self.fp_enc = nn.Sequential(
                nn.Linear(fp_dim, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, 96),
                nn.LayerNorm(96),
                nn.GELU(),
            )
            drug_in_dim += 96

        self.drug_gate = nn.Sequential(
            nn.Linear(drug_in_dim, drug_in_dim),
            nn.Sigmoid(),
        )
        self.drug_proj = nn.Sequential(
            nn.Linear(drug_in_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim),
            nn.LayerNorm(emb_dim),
        )

        # ---- Modality-Specific Cell Encoders + Gated Fusion ----
        self.mod_encoders = nn.ModuleDict()
        mod_dims = {"expr": (expr_dim, 256, 128), "cnv": (cnv_dim, 128, 64), "mut": (mut_dim, 128, 64)}
        total_mod_out = 0
        for m in self.omics_modalities:
            in_d, hid_d, out_d = mod_dims[m]
            self.mod_encoders[m] = nn.Sequential(
                nn.Linear(in_d, hid_d),
                nn.LayerNorm(hid_d),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hid_d, out_d),
                nn.LayerNorm(out_d),
                nn.GELU(),
            )
            total_mod_out += out_d

        # Gated modality attention
        self.mod_gate = nn.Sequential(
            nn.Linear(total_mod_out, total_mod_out),
            nn.Sigmoid(),
        )
        self.cell_proj = nn.Sequential(
            nn.Linear(total_mod_out, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim),
            nn.LayerNorm(emb_dim),
        )

        # ---- Interaction Head ----
        if use_bilinear:
            inter_dim = emb_dim * 4  # [d, c, d*c, |d-c|]
        else:
            inter_dim = emb_dim * 2  # [d, c]

        self.head_in = nn.Sequential(
            nn.Linear(inter_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head_res = nn.Sequential(
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
        )
        self.head_out = nn.Linear(256, 1)

    def encode_drugs(self, bg: BatchedGraph, return_attn=False):
        h = self.node_enc(bg.x)
        hs = []
        for layer in self.gnn_layers:
            h = layer(h, bg.edge_index, bg.edge_attr, drop_edge_p=self.drop_edge)
            hs.append(h)
        h_jk = torch.cat(hs, dim=-1)  # (N, drug_hidden * layers)

        g_mean = scatter_mean(h_jk, bg.batch, bg.num_graphs, bg.graph_counts)
        if self.use_attn_pool:
            logits = self.attn_gate(h_jk)
            g_attn, alpha = dense_attn_pool(h_jk, logits, bg)
            g = torch.cat([g_attn, g_mean], dim=-1)
        else:
            alpha = None
            g_max = dense_max_pool(h_jk, bg)
            g = torch.cat([g_mean, g_max], dim=-1)

        parts = [g]
        if self.use_physchem and bg.physchem is not None:
            parts.append(self.phys_enc(bg.physchem))
        if self.use_fp and bg.fp is not None:
            parts.append(self.fp_enc(bg.fp))
        g_all = torch.cat(parts, dim=-1)
        g_all = g_all * self.drug_gate(g_all)

        emb = self.drug_proj(g_all)
        if return_attn:
            return emb, alpha
        return emb

    def encode_cells(self, x_expr, x_cnv, x_mut):
        inputs = {"expr": x_expr, "cnv": x_cnv, "mut": x_mut}
        parts = [self.mod_encoders[m](inputs[m]) for m in self.omics_modalities]
        cat = torch.cat(parts, dim=-1)
        gated = cat * self.mod_gate(cat)
        return self.cell_proj(gated)

    def predict_from_emb(self, d_emb, c_emb):
        if self.use_bilinear:
            inter = torch.cat([d_emb, c_emb, d_emb * c_emb, torch.abs(d_emb - c_emb)], dim=-1)
        else:
            inter = torch.cat([d_emb, c_emb], dim=-1)
        h = self.head_in(inter)
        h = F.gelu(h + self.head_res(h))
        return self.head_out(h).squeeze(-1)

    def forward(self, d_emb, x_expr, x_cnv, x_mut):
        c_emb = self.encode_cells(x_expr, x_cnv, x_mut)
        return self.predict_from_emb(d_emb, c_emb)


# ---------------- 2. Baseline: Vanilla-GIN (Original manuscript) ----------------
class VanillaGIN(nn.Module):
    def __init__(self, node_dim=42, cell_in=6000, hidden=64, out_dim=128):
        super().__init__()
        self.lin0 = nn.Linear(node_dim, hidden)
        self.mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            for _ in range(3)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(3)])
        self.drug_proj = nn.Sequential(nn.Linear(hidden * 2, out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim))
        self.cell_mlp = nn.Sequential(
            nn.Linear(cell_in, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, out_dim),
        )
        self.fusion = nn.Sequential(
            nn.Linear(out_dim * 2, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 1),
        )

    def encode_drugs(self, bg: BatchedGraph):
        x = F.relu(self.lin0(bg.x))
        src, dst = bg.edge_index[0], bg.edge_index[1]
        for mlp, norm in zip(self.mlps, self.norms):
            agg = scatter_sum(x[src], dst, x.size(0))
            x = F.relu(norm(mlp(x + agg)))
        g = torch.cat([scatter_mean(x, bg.batch, bg.num_graphs, bg.graph_counts),
                       dense_max_pool(x, bg)], dim=-1)
        return self.drug_proj(g)

    def forward(self, d_emb, x_expr, x_cnv, x_mut):
        c = self.cell_mlp(torch.cat([x_expr, x_cnv, x_mut], dim=-1))
        return self.fusion(torch.cat([d_emb, c], dim=-1)).squeeze(-1)


# ---------------- 3. Baseline: Graph-GCN (GraphDRP/DeepCDR style) ----------------
class GraphGCN(nn.Module):
    def __init__(self, node_dim=42, cell_in=6000, hidden=96, out_dim=128):
        super().__init__()
        self.lin0 = nn.Linear(node_dim, hidden)
        self.layers = nn.ModuleList([GCNLayer(hidden, dropout=0.1) for _ in range(3)])
        self.drug_proj = nn.Sequential(nn.Linear(hidden * 2, out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim))
        self.cell_mlp = nn.Sequential(
            nn.Linear(cell_in, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, out_dim),
        )
        self.fusion = nn.Sequential(
            nn.Linear(out_dim * 2, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 1),
        )

    def encode_drugs(self, bg: BatchedGraph):
        x = F.relu(self.lin0(bg.x))
        for layer in self.layers:
            x = layer(x, bg.edge_index, bg.deg_inv_sqrt)
        g = torch.cat([scatter_mean(x, bg.batch, bg.num_graphs, bg.graph_counts),
                       dense_max_pool(x, bg)], dim=-1)
        return self.drug_proj(g)

    def forward(self, d_emb, x_expr, x_cnv, x_mut):
        c = self.cell_mlp(torch.cat([x_expr, x_cnv, x_mut], dim=-1))
        return self.fusion(torch.cat([d_emb, c], dim=-1)).squeeze(-1)


# ---------------- 4. Baseline: Fingerprint-MLP ----------------
class FingerprintMLP(nn.Module):
    def __init__(self, fp_dim=1024, cell_in=6000):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(fp_dim + cell_in, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, fp, x_expr, x_cnv, x_mut):
        return self.net(torch.cat([fp, x_expr, x_cnv, x_mut], dim=-1)).squeeze(-1)
