# -*- coding: utf-8 -*-
"""
scripts/00_download_raw_data.py
Download publicly available GDSC1/GDSC2 dose-response tables and Sanger Cell Model Passports
(DepMap @ Sanger) multi-omics files into data/raw/.
"""
import os
import sys
import time
import zipfile
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "model_list_20260811.csv": "https://cog.sanger.ac.uk/cmp/download/model_list_20260811.csv",
    "GDSC1_fitted_dose_response_27Oct23.xlsx": "https://cmp.cog.sanger.ac.uk/download/GDSC1_fitted_dose_response_27Oct23.xlsx",
    "GDSC2_fitted_dose_response_27Oct23.xlsx": "https://cmp.cog.sanger.ac.uk/download/GDSC2_fitted_dose_response_27Oct23.xlsx",
    "screened_compounds_rel_8.5.csv": "https://cmp.cog.sanger.ac.uk/download/screened_compounds_rel_8.5.csv",
    "rnaseq_merged_20260323.zip": "https://cog.sanger.ac.uk/cmp/download/rnaseq_merged_20260323.zip",
    "mutations_all_20260724.zip": "https://cog.sanger.ac.uk/cmp/download/mutations_all_20260724.zip",
    "WES_pureCN_CNV_genes_20250207.zip": "https://cog.sanger.ac.uk/cmp/download/WES_pureCN_CNV_genes_20250207.zip",
}

EXTRACT_TARGETS = [
    ("rnaseq_merged_20260323.zip", "rnaseq_merged_rsem_tpm_20260323.csv", "expression_tpm_20260323.csv"),
    ("WES_pureCN_CNV_genes_20250207.zip", "WES_pureCN_CNV_genes_total_copy_number_20250207.csv", "cnv_total_copy_number_20250207.csv"),
    ("mutations_all_20260724.zip", "mutations_all_20260724.csv", "mutations_all_20260724.csv"),
]


def download_file(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest.name} already exists", flush=True)
        return
    print(f"[download] {dest.name} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        t0 = time.time()
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total and time.time() - t0 > 3:
                sys.stdout.write(f"\r  {dest.name}: {done/total*100:5.1f}% ({done/1e6:.1f} MB)")
                sys.stdout.flush()
                t0 = time.time()
    print(f"\r[done] {dest.name} ({dest.stat().st_size/1e6:.1f} MB)", flush=True)


def extract_archives():
    for zname, member, outname in EXTRACT_TARGETS:
        zpath = RAW_DIR / zname
        opath = RAW_DIR / outname
        if opath.exists() and opath.stat().st_size > 0:
            print(f"[skip extract] {outname}", flush=True)
            continue
        if not zpath.exists():
            print(f"[warn] missing archive {zname}", flush=True)
            continue
        print(f"[extract] {member} -> {outname} ...", flush=True)
        with zipfile.ZipFile(zpath) as zf, zf.open(member) as src, open(opath, "wb") as dst:
            shutil.copyfileobj(src, dst)
        print(f"[done] {outname} ({opath.stat().st_size/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    import shutil
    for fname, url in FILES.items():
        try:
            download_file(url, RAW_DIR / fname)
        except Exception as exc:
            print(f"[FAIL] {fname}: {exc}", flush=True)
    extract_archives()
    print("RAW DATA DOWNLOAD & EXTRACTION COMPLETE.", flush=True)
