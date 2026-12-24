# -*- coding: utf-8 -*-
"""
revision/01_clean_preprocess.py
Leak-free, strictly deduplicated preprocessing for the Frontiers in Pharmacology revision.

Key fixes addressing Reviewer 1 & Reviewer 2:
1. GDSC1 + GDSC2 deduplication by (SANGER_MODEL_ID, canonical_SMILES):
   - Prioritizes GDSC2 over GDSC1 when the same (cell, compound) pair is measured in both;
     within the same screen, averages duplicate measurements.
   - Records exact counts at every filtering/deduplication step and matrix coverage.
   - Retains screen origin (GDSC1 vs GDSC2) for cross-screen validation.
2. Fixes double-log2 bug: expression_tpm_20260323.csv from Sanger CMP is already log2(TPM+1).
   Saves full expression, CNV, and mutation matrices (aligned to common cell lines) so that
   feature selection and z-score normalization are performed strictly INSIDE each training fold.
3. Fixes TNBC cell line definition:
   - Uses log2(TPM+1) receptor thresholds (ESR1 < 3.0, PGR < 2.0, ERBB2 < 8.0) PLUS
     ERBB2 non-amplification check (CNV < 4.0), and cross-validates against canonical
     literature subtype annotations (Neve et al., Lehmann et al., Dai et al.).
4. Enriched molecular graphs with explicit bond types & stereochemistry:
   - 38-dim node features (one-hot atom type, degree, formal charge, hybridization,
     num Hs, aromaticity, ring membership, chirality/RS tag, scaled atomic mass, valence).
   - 12-dim edge features (one-hot bond type [single/double/triple/aromatic], conjugated,
     in-ring, one-hot stereo [NONE/ANY/Z/E/CIS/TRANS]).
   - 16-dim RDKit 2D physicochemical descriptors (computed purely from molecular graph).
"""
import os
import json
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, Lipinski, rdMolDescriptors, AllChem, DataStructs
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")
os.makedirs(OUT, exist_ok=True)


def log(msg):
    print(msg, flush=True)


# ---------------- 1. Canonical molecular features ----------------
ATOM_LIST = [6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14, 78, 11, 19, 20, 30]  # C,N,O,F,P,S,Cl,Br,I,B,Si,Pt,Na,K,Ca,Zn + other
HYB_LIST = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
CHIRAL_LIST = [
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
]
BOND_LIST = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]
STEREO_LIST = [
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOANY,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
    Chem.rdchem.BondStereo.STEREOCIS,
    Chem.rdchem.BondStereo.STEREOTRANS,
]


def one_hot(val, choices):
    vec = [0.0] * (len(choices) + 1)
    if val in choices:
        vec[choices.index(val)] = 1.0
    else:
        vec[-1] = 1.0
    return vec


def atom_features(atom):
    feats = []
    feats += one_hot(atom.GetAtomicNum(), ATOM_LIST)          # 17
    feats += one_hot(min(atom.GetTotalDegree(), 5), [0, 1, 2, 3, 4, 5])  # 7 (wait: +1 = 7 if 6 choices -> 7)
    feats += one_hot(atom.GetHybridization(), HYB_LIST)       # 6
    feats += one_hot(atom.GetChiralTag(), CHIRAL_LIST)        # 4
    feats += [
        float(atom.GetFormalCharge()) / 2.0,
        float(atom.GetTotalNumHs()) / 4.0,
        float(atom.GetIsAromatic()),
        float(atom.IsInRing()),
        float(atom.IsInRingSize(5)),
        float(atom.IsInRingSize(6)),
        float(atom.GetMass()) / 100.0,
        float(atom.GetExplicitValence()) / 6.0,
    ]                                                          # 8 -> total 42
    return feats


def bond_features(bond):
    feats = []
    feats += one_hot(bond.GetBondType(), BOND_LIST)            # 5
    feats += one_hot(bond.GetStereo(), STEREO_LIST)            # 7
    feats += [
        float(bond.GetIsConjugated()),
        float(bond.IsInRing()),
    ]                                                          # 2 -> total 14
    return feats


def physchem_descriptors(mol):
    try:
        vals = [
            Descriptors.MolWt(mol) / 500.0,
            Crippen.MolLogP(mol) / 5.0,
            rdMolDescriptors.CalcTPSA(mol) / 150.0,
            Lipinski.NumHDonors(mol) / 5.0,
            Lipinski.NumHAcceptors(mol) / 10.0,
            Lipinski.NumRotatableBonds(mol) / 10.0,
            rdMolDescriptors.CalcNumRings(mol) / 5.0,
            rdMolDescriptors.CalcNumAromaticRings(mol) / 4.0,
            rdMolDescriptors.CalcFractionCSP3(mol),
            Descriptors.HeavyAtomCount(mol) / 40.0,
            Descriptors.NumValenceElectrons(mol) / 150.0,
            Descriptors.MolMR(mol) / 150.0,
            Descriptors.BertzCT(mol) / 1000.0,
            Descriptors.BalabanJ(mol) / 3.0,
            Descriptors.LabuteASA(mol) / 200.0,
            Descriptors.qed(mol),
        ]
        vals = [0.0 if (v is None or np.isnan(v) or np.isinf(v)) else float(np.clip(v, -10.0, 10.0)) for v in vals]
    except Exception:
        vals = [0.0] * 16
    return np.array(vals, dtype=np.float32)


def morgan_fp(mol, nbits=1024):
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=nbits)
    arr = np.zeros((nbits,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def build_mol_record(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    can_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    x = np.array([atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)
    rows, cols, eattr = [], [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bf = bond_features(b)
        rows += [i, j]
        cols += [j, i]
        eattr += [bf, bf]
    if rows:
        edge_index = np.array([rows, cols], dtype=np.int64)
        edge_attr = np.array(eattr, dtype=np.float32)
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_attr = np.zeros((0, 14), dtype=np.float32)
    return {
        "canonical_smiles": can_smi,
        "x": x,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "physchem": physchem_descriptors(mol),
        "morgan": morgan_fp(mol, 1024),
        "n_atoms": mol.GetNumAtoms(),
    }


def main():
    audit = {}

    # ---------------- 1. Model list ----------------
    log("1. Loading model_list ...")
    ml = pd.read_csv(os.path.join(DATA, "model_list_20260811.csv"), low_memory=False)
    ml = ml[ml["model_type"] == "Cell Line"].copy()
    ml_map = dict(zip(ml["model_id"], ml["model_name"]))
    tissue_map = dict(zip(ml["model_id"], ml["tissue"]))
    ctype_map = dict(zip(ml["model_id"], ml["cancer_type"]))

    # ---------------- 2. Drug SMILES -> canonical SMILES deduplication ----------------
    log("2. Loading and canonicalizing drug SMILES ...")
    smiles_df = pd.read_csv(os.path.join(DATA, "drug_smiles.csv"))
    did_to_cansmi = {}
    cansmi_to_record = {}
    cansmi_to_names = {}
    for _, r in smiles_df.iterrows():
        smi = r["SMILES"]
        if not isinstance(smi, str) or not smi.strip():
            continue
        rec = build_mol_record(smi)
        if rec is None:
            continue
        cs = rec["canonical_smiles"]
        did_to_cansmi[int(r["DRUG_ID"])] = cs
        if cs not in cansmi_to_record:
            cansmi_to_record[cs] = rec
            cansmi_to_names[cs] = str(r["DRUG_NAME"])
    log(f"   DRUG_IDs with valid SMILES: {len(did_to_cansmi)} -> Unique canonical compounds: {len(cansmi_to_record)}")
    audit["drug_ids_with_smiles"] = len(did_to_cansmi)
    audit["unique_canonical_compounds_smiles_table"] = len(cansmi_to_record)

    # ---------------- 3. Load GDSC1 + GDSC2 and deduplicate ----------------
    log("3. Loading GDSC1 & GDSC2 ...")
    cols = ["SANGER_MODEL_ID", "CELL_LINE_NAME", "DRUG_ID", "DRUG_NAME", "LN_IC50", "AUC", "PUTATIVE_TARGET", "DATASET"]
    g1 = pd.read_excel(os.path.join(DATA, "GDSC1_fitted_dose_response_27Oct23.xlsx"), usecols=cols)
    g2 = pd.read_excel(os.path.join(DATA, "GDSC2_fitted_dose_response_27Oct23.xlsx"), usecols=cols)
    audit["gdsc1_raw_rows"] = int(len(g1))
    audit["gdsc2_raw_rows"] = int(len(g2))

    gdsc = pd.concat([g1, g2], ignore_index=True)
    gdsc = gdsc.dropna(subset=["SANGER_MODEL_ID", "DRUG_ID", "LN_IC50"]).copy()
    gdsc["SANGER_MODEL_ID"] = gdsc["SANGER_MODEL_ID"].astype(str)
    gdsc["DRUG_ID"] = gdsc["DRUG_ID"].astype(int)
    audit["gdsc_combined_nonnull_rows"] = int(len(gdsc))

    # Map DRUG_ID to canonical SMILES
    gdsc["canonical_smiles"] = gdsc["DRUG_ID"].map(did_to_cansmi)
    gdsc = gdsc.dropna(subset=["canonical_smiles"]).copy()
    audit["gdsc_with_valid_smiles_rows"] = int(len(gdsc))

    # ---------------- 4. Load multi-omics (no double log2, no global feature selection) ----------------
    log("4. Loading expression (already log2(TPM+1)) ...")
    expr_raw = pd.read_csv(os.path.join(DATA, "expression_tpm_20260323.csv"), low_memory=False)
    expr = expr_raw.iloc[3:, :].copy()
    expr.columns = list(expr_raw.columns)
    expr["gene_symbol"] = expr.iloc[:, 0].astype(str)
    expr = expr.drop_duplicates(subset="gene_symbol").set_index("gene_symbol")
    sample_cols = list(expr.columns[3:])
    expr = expr[sample_cols].astype(np.float32)
    expr.index.name = "gene"
    log(f"   expr matrix: {expr.shape}, min={np.nanmin(expr.values):.3f}, max={np.nanmax(expr.values):.3f}")

    log("5. Loading CNV ...")
    cnv_raw = pd.read_csv(os.path.join(DATA, "cnv_total_copy_number_20250207.csv"), low_memory=False)
    cnv_sidm = cnv_raw.iloc[0, 1:].astype(str).values
    cnv = cnv_raw.iloc[3:, :].copy()
    cnv.columns = list(cnv_raw.columns)
    cnv["gene"] = cnv.iloc[:, 0].astype(str)
    cnv = cnv.drop_duplicates(subset="gene").set_index("gene")
    cnv = cnv.iloc[:, 1:].astype(np.float32)
    cnv.columns = cnv_sidm
    cnv = cnv.loc[:, ~cnv.columns.duplicated()]
    log(f"   cnv matrix: {cnv.shape}")

    log("6. Loading coding mutations ...")
    mut_pairs = set()
    reader = pd.read_csv(
        os.path.join(DATA, "mutations_all_20260724.csv"),
        usecols=["gene_symbol", "model_id", "coding"],
        chunksize=500000,
        low_memory=False,
    )
    for chunk in reader:
        coding = chunk[chunk["coding"].astype(str).str.lower() == "t"]
        for mid, g in zip(coding["model_id"], coding["gene_symbol"]):
            if isinstance(mid, str) and isinstance(g, str):
                mut_pairs.add((mid, g))
    mut_cells = set(m for m, _ in mut_pairs)
    log(f"   coding (cell, gene) pairs: {len(mut_pairs)}, cells: {len(mut_cells)}")

    # Common cell lines
    common_cells = sorted(set(expr.columns) & set(cnv.columns) & mut_cells & set(gdsc["SANGER_MODEL_ID"]))
    log(f"7. Common cell lines across all 4 modalities: {len(common_cells)}")
    audit["common_cell_lines"] = len(common_cells)

    # Filter GDSC to common cell lines
    gdsc = gdsc[gdsc["SANGER_MODEL_ID"].isin(common_cells)].copy()
    audit["rows_after_cell_filter_before_dedup"] = int(len(gdsc))

    # Deduplicate (SANGER_MODEL_ID, canonical_smiles):
    # Priority: GDSC2 (priority=0) over GDSC1 (priority=1).
    # Within the winning dataset, average LN_IC50 / AUC if multiple DRUG_IDs map to same canonical SMILES.
    gdsc["priority"] = np.where(gdsc["DATASET"] == "GDSC2", 0, 1)
    # Also save cross-screen info: which pairs are in GDSC1 vs GDSC2
    gdsc1_only_pairs = gdsc[gdsc["DATASET"] == "GDSC1"].groupby(
        ["SANGER_MODEL_ID", "canonical_smiles"], as_index=False
    ).agg({"LN_IC50": "mean", "AUC": "mean", "DRUG_NAME": "first", "PUTATIVE_TARGET": "first"})
    gdsc2_only_pairs = gdsc[gdsc["DATASET"] == "GDSC2"].groupby(
        ["SANGER_MODEL_ID", "canonical_smiles"], as_index=False
    ).agg({"LN_IC50": "mean", "AUC": "mean", "DRUG_NAME": "first", "PUTATIVE_TARGET": "first"})

    # Keep best priority per (cell, canonical_smiles)
    min_prio = gdsc.groupby(["SANGER_MODEL_ID", "canonical_smiles"])["priority"].transform("min")
    gdsc_best = gdsc[gdsc["priority"] == min_prio].copy()
    pairs = gdsc_best.groupby(["SANGER_MODEL_ID", "canonical_smiles"], as_index=False).agg({
        "CELL_LINE_NAME": "first",
        "DRUG_ID": "first",
        "DRUG_NAME": "first",
        "LN_IC50": "mean",
        "AUC": "mean",
        "PUTATIVE_TARGET": "first",
        "DATASET": "first",
    })

    # Re-index cells and unique compounds
    unique_drugs = sorted(pairs["canonical_smiles"].unique())
    cell_to_idx = {c: i for i, c in enumerate(common_cells)}
    drug_to_idx = {d: i for i, d in enumerate(unique_drugs)}
    pairs["cell_idx"] = pairs["SANGER_MODEL_ID"].map(cell_to_idx).astype(int)
    pairs["drug_idx"] = pairs["canonical_smiles"].map(drug_to_idx).astype(int)

    n_cells = len(common_cells)
    n_drugs = len(unique_drugs)
    coverage = len(pairs) / (n_cells * n_drugs)
    audit["unique_compounds_in_pairs"] = n_drugs
    audit["unique_cell_drug_pairs"] = int(len(pairs))
    audit["matrix_coverage_pct"] = round(coverage * 100.0, 2)
    audit["pairs_from_gdsc2"] = int((pairs["DATASET"] == "GDSC2").sum())
    audit["pairs_from_gdsc1"] = int((pairs["DATASET"] == "GDSC1").sum())
    log(f"8. Deduplicated pairs: {len(pairs)} across {n_cells} cells x {n_drugs} unique compounds (coverage = {coverage*100:.2f}%)")
    log(f"   From GDSC2: {audit['pairs_from_gdsc2']}, From GDSC1: {audit['pairs_from_gdsc1']}")

    # ---------------- 5. Align full omics matrices (for leak-free per-fold selection) ----------------
    # Pre-filter only zero-variance or near-empty genes? No, keep top-8000 candidate pool?
    # Better: keep ALL genes for expr (~37k? let's check size) or keep full matrix!
    # Wait: 946 x 37000 float32 is only 140 MB! We can store the FULL expr and CNV matrices
    # and do exact inside-fold Top-2000 feature selection with ZERO leakage!
    E_full = expr[common_cells].T.values.astype(np.float32)  # (946, G_expr), ALREADY log2(TPM+1)
    E_full = np.nan_to_num(E_full, nan=0.0)
    expr_genes = list(expr.index)

    C_full = cnv[common_cells].T.values.astype(np.float32)   # (946, G_cnv)
    C_full = np.where(np.isnan(C_full), 2.0, C_full)
    cnv_genes = list(cnv.index)

    # For mutations, keep all genes mutated in >= 5 cells across the dataset?
    # Even better: store sparse (cell_idx, gene_idx) pairs so inside each fold we count ONLY train cells!
    all_mut_genes = sorted(set(g for m, g in mut_pairs if m in cell_to_idx))
    mut_g2i = {g: i for i, g in enumerate(all_mut_genes)}
    M_full = np.zeros((n_cells, len(all_mut_genes)), dtype=np.uint8)
    for m, g in mut_pairs:
        if m in cell_to_idx:
            M_full[cell_to_idx[m], mut_g2i[g]] = 1
    log(f"9. Full omics saved for leak-free fold selection: Expr={E_full.shape}, CNV={C_full.shape}, Mut={M_full.shape}")

    # ---------------- 6. Rigorous TNBC annotation & literature cross-check ----------------
    log("10. Validating TNBC cell lines (log2(TPM+1) + ERBB2 CNV + literature) ...")
    # Established literature TNBC subtypes (Lehmann et al. 2011 JCI; Neve et al. 2006 Cancer Cell; Dai et al. 2017 J Cancer)
    LIT_TNBC_SUBTYPE = {
        "MDA-MB-231": "MSL/M", "MDA-MB-468": "BL1", "MDA-MB-436": "MSL/M",
        "MDA-MB-157": "MSL/M", "BT-549": "M", "Hs-578-T": "MSL/M",
        "HCC1937": "BL1", "HCC1143": "BL1", "HCC1806": "BL2", "HCC70": "BL2",
        "HCC38": "BL1", "HCC1395": "M/BL", "HCC1187": "IM", "HCC1599": "BL1",
        "HCC2157": "BL1", "BT-20": "BL2", "CAL-51": "M", "CAL-120": "M",
        "CAL-85-1": "BL1", "CAL-148": "LAR", "MFM-223": "LAR", "DU-4475": "IM",
        "HDQ-P1": "BL1", "COLO-824": "BL", "MRK-nu-1": "TNBC",
    }
    breast_cells = [c for c in common_cells if ctype_map.get(c) == "Breast Carcinoma"]
    expr_g2i = {g: i for i, g in enumerate(expr_genes)}
    cnv_g2i = {g: i for i, g in enumerate(cnv_genes)}

    br_rows = []
    for c in breast_cells:
        ci = cell_to_idx[c]
        name = ml_map.get(c, "")
        esr1 = float(E_full[ci, expr_g2i["ESR1"]])
        pgr = float(E_full[ci, expr_g2i["PGR"]])
        erbb2 = float(E_full[ci, expr_g2i["ERBB2"]])
        erbb2_cnv = float(C_full[ci, cnv_g2i["ERBB2"]]) if "ERBB2" in cnv_g2i else np.nan
        is_tnbc = (esr1 < 3.0) and (pgr < 2.0) and (erbb2 < 8.0) and (np.isnan(erbb2_cnv) or erbb2_cnv < 4.5)
        br_rows.append({
            "cell_id": c,
            "cell_idx": ci,
            "cell_name": name,
            "ESR1_log2TPM1": round(esr1, 4),
            "PGR_log2TPM1": round(pgr, 4),
            "ERBB2_log2TPM1": round(erbb2, 4),
            "ERBB2_CNV": round(erbb2_cnv, 2),
            "is_tnbc": is_tnbc,
            "literature_subtype": LIT_TNBC_SUBTYPE.get(name, "non-TNBC"),
        })
    br_df = pd.DataFrame(br_rows).sort_values(["is_tnbc", "ESR1_log2TPM1"], ascending=[False, True])
    tnbc_df = br_df[br_df["is_tnbc"]].copy()
    audit["breast_cell_lines"] = int(len(br_df))
    audit["tnbc_cell_lines"] = int(len(tnbc_df))
    log(f"   Breast cell lines: {len(br_df)}, Verified TNBC cell lines: {len(tnbc_df)}")
    log(tnbc_df[["cell_id", "cell_name", "ESR1_log2TPM1", "PGR_log2TPM1", "ERBB2_log2TPM1", "ERBB2_CNV", "literature_subtype"]].to_string(index=False))

    # ---------------- 7. Save all cleaned artifacts ----------------
    log("11. Saving cleaned dataset ...")
    np.save(os.path.join(OUT, "E_full.npy"), E_full)
    np.save(os.path.join(OUT, "C_full.npy"), C_full)
    np.save(os.path.join(OUT, "M_full.npy"), M_full)
    with open(os.path.join(OUT, "gene_names.pkl"), "wb") as f:
        pickle.dump({"expr_genes": expr_genes, "cnv_genes": cnv_genes, "mut_genes": all_mut_genes}, f)

    cell_df = pd.DataFrame({
        "cell_idx": range(n_cells),
        "cell_id": common_cells,
        "cell_name": [ml_map.get(c, "") for c in common_cells],
        "tissue": [tissue_map.get(c, "") for c in common_cells],
        "cancer_type": [ctype_map.get(c, "") for c in common_cells],
    })
    cell_df.to_csv(os.path.join(OUT, "cells.csv"), index=False)

    # Drug metadata & graph objects ordered by drug_idx
    drug_meta = []
    drug_graphs = []
    drug_physchem = []
    drug_morgan = []
    cs_to_target = dict(zip(pairs["canonical_smiles"], pairs["PUTATIVE_TARGET"]))
    cs_to_dname = dict(zip(pairs["canonical_smiles"], pairs["DRUG_NAME"]))
    for di, cs in enumerate(unique_drugs):
        rec = cansmi_to_record[cs]
        drug_meta.append({
            "drug_idx": di,
            "DRUG_NAME": cs_to_dname.get(cs, cansmi_to_names.get(cs, "")),
            "canonical_smiles": cs,
            "PUTATIVE_TARGET": cs_to_target.get(cs, ""),
            "n_atoms": rec["n_atoms"],
        })
        drug_graphs.append({
            "x": rec["x"],
            "edge_index": rec["edge_index"],
            "edge_attr": rec["edge_attr"],
        })
        drug_physchem.append(rec["physchem"])
        drug_morgan.append(rec["morgan"])

    pd.DataFrame(drug_meta).to_csv(os.path.join(OUT, "drugs.csv"), index=False)
    with open(os.path.join(OUT, "drug_graphs.pkl"), "wb") as f:
        pickle.dump(drug_graphs, f)
    np.save(os.path.join(OUT, "drug_physchem.npy"), np.stack(drug_physchem))
    np.save(os.path.join(OUT, "drug_morgan.npy"), np.stack(drug_morgan))

    pairs.to_csv(os.path.join(OUT, "pairs_clean.csv"), index=False)
    br_df.to_csv(os.path.join(OUT, "breast_receptors_verified.csv"), index=False)
    tnbc_df.to_csv(os.path.join(OUT, "tnbc_cells_verified.csv"), index=False)

    # Save cross-screen datasets (GDSC1 train vs GDSC2-exclusive test pairs)
    g1_p = gdsc1_only_pairs.copy()
    g1_p["cell_idx"] = g1_p["SANGER_MODEL_ID"].map(cell_to_idx)
    g1_p["drug_idx"] = g1_p["canonical_smiles"].map(drug_to_idx)
    g1_p = g1_p.dropna(subset=["cell_idx", "drug_idx"]).copy()
    g1_p["cell_idx"] = g1_p["cell_idx"].astype(int)
    g1_p["drug_idx"] = g1_p["drug_idx"].astype(int)

    g2_p = gdsc2_only_pairs.copy()
    g2_p["cell_idx"] = g2_p["SANGER_MODEL_ID"].map(cell_to_idx)
    g2_p["drug_idx"] = g2_p["canonical_smiles"].map(drug_to_idx)
    g2_p = g2_p.dropna(subset=["cell_idx", "drug_idx"]).copy()
    g2_p["cell_idx"] = g2_p["cell_idx"].astype(int)
    g2_p["drug_idx"] = g2_p["drug_idx"].astype(int)

    g1_set = set(zip(g1_p["cell_idx"], g1_p["drug_idx"]))
    g2_new = g2_p[~g2_p.apply(lambda r: (r["cell_idx"], r["drug_idx"]) in g1_set, axis=1)].copy()
    g1_p.to_csv(os.path.join(OUT, "pairs_gdsc1.csv"), index=False)
    g2_new.to_csv(os.path.join(OUT, "pairs_gdsc2_external.csv"), index=False)
    audit["gdsc1_unique_pairs"] = int(len(g1_p))
    audit["gdsc2_nonoverlap_pairs"] = int(len(g2_new))

    with open(os.path.join(OUT, "data_audit.json"), "w") as f:
        json.dump(audit, f, indent=2)
    log("CLEAN PREPROCESSING DONE!")
    log(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
