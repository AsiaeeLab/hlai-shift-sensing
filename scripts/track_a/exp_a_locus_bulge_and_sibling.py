#!/usr/bin/env python3
"""Swarm Experiment A: Locus-Stratified Bulge Sensor (Task A1) & Within-Exact-HLA Control (Task A2).

Task A1 — Locus-Stratified Bulge Sensor ("3 Separate HLA-Restricted Sensors"):
  Tests Nebojsa Jojic's hypothesis on the exact 35-contrast paired benchmark
  (16-lineage LOLO, strict lineage-purged 5-study LOSO, zero-HLA-overlap
  SK-Mel-28 8-run transfer & 4-run drug wt vs dr concordance) and on Newey
  (2018, n=34, 4 CRC PDOs: Cross-PDO vs Within-PDO paired concordance).
  Evaluates weighted Delta(w_l * mu_l) vs unweighted Delta(mu_l) locus-stratified
  Bulge-AA (P4-P7), Bulge-4c (Coarse96), single-locus bulge sensors (A, B, C),
  Non-Anchors (P1, P3-P8), and concatenated [Cond. A/B/C (2 df), 3x Unweighted Bulge-AA],
  with explicit handling of sparse locus counts (min_peps >= 20 gating, Laplace/
  precision shrinkage, and dropping sparse runs N=33 / 2x A+C).

Task A2 — Within-Exact-HLA-Allele Control for Figure 1D:
  Across all 8 proteome-matched perturbation contrasts (ITO57T, ITO58M, ITO66T,
  UWB1.289, MaMel 24h, MaMel 72h, A375 TGFb, SKMEL5 MEKi), quantifies:
    1. Parent-protein -> peptide log2FC R^2: overall, within HLA-A/B/C,
       count-weighted mean R^2 strictly within each exact 4-digit HLA allele,
       and partial R^2 after removing exact HLA-allele fixed effects.
    2. >2x sibling divergence (>1.0 log2FC spread within parent protein):
       overall, strictly among same-protein sibling pairs bound to the EXACT SAME
       4-digit HLA allele (% proteins and % pairs), within-locus (A-A, B-B, C-C)
       vs cross-locus (B vs A), and top-50% high-abundance peptides only.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from pathlib import Path

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "TF_NUM_INTRAOP_THREADS",
    "TF_NUM_INTEROP_THREADS",
):
    os.environ[_v] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "code"))
sys.path.insert(0, str(REPO / "code" / "salvage"))

from representations import AMINO_ACIDS  # noqa: E402
import exp7_distributional_sensing as exp7  # noqa: E402

SEED = 20261116
AA_LIST = list(AMINO_ACIDS)
AA_SET = set(AA_LIST)
AA_IDX = {a: i for i, a in enumerate(AA_LIST)}
LOCI = ("A", "B", "C")
LOC_IDX = {"A": 0, "B": 1, "C": 2}

OUT_DIR = Path(os.environ.get("SALVAGE_RESULTS", REPO / "code-deposit/results")) / "track_a"
SWARM_DATA = Path(os.environ.get("SWARM_DATA", os.environ.get("DATA_DIR", REPO / "data/external/swarm_data")))
EXT_BRIDGE_35 = REPO / "code-deposit/data/processed/paired_35_contrasts_9mer_weights.tsv.gz"
MHC_CACHE = REPO / "data/processed/salvage_followup/benchmark35_and_external_mhcflurry_donor_alleles.tsv.gz"
SKMEL5_NON9_CACHE = SWARM_DATA / "skmel5_non9mer_mhcflurry_calls.tsv.gz"


def pos_cols(positions_1based: list[int]) -> np.ndarray:
    """Return 0-based column indices in 9x20 PosAA180 for 1-based positions."""
    cols: list[int] = []
    for p in positions_1based:
        cols.extend(range((p - 1) * 20, p * 20))
    return np.array(cols, dtype=int)


COLS_FULL = pos_cols([1, 2, 3, 4, 5, 6, 7, 8, 9])
COLS_BULGE = pos_cols([4, 5, 6, 7])
COLS_NONANCHOR = pos_cols([1, 3, 4, 5, 6, 7, 8])
COLS_ANCHOR = pos_cols([2, 9])


# =============================================================================
# TASK A1: Locus-Stratified Bulge Sensor on 35 Contrasts, SK-Mel-28, and Newey
# =============================================================================
def load_mhc_lookup() -> dict[tuple[str, str], tuple[str, str, float]]:
    """Load donor-specific MHCflurry calls: (lineage, peptide) -> (allele, locus, aff_nM)."""
    mhc_df = pd.read_csv(MHC_CACHE, sep="\t")
    lookup: dict[tuple[str, str], tuple[str, str, float]] = {}
    for r in mhc_df.itertuples(index=False):
        lookup[(str(r.lineage), str(r.peptide))] = (
            str(r.best_allele),
            str(r.best_locus),
            float(r.affinity_nM),
        )
    return lookup


def eval_3benchmarks_exact(
    X_35: np.ndarray,
    y_35: np.ndarray,
    lineages_35: np.ndarray,
    studies_35: np.ndarray,
    X_tr_sk: np.ndarray,
    y_tr_sk: np.ndarray,
    g_tr_sk: np.ndarray,
    X_te_sk: np.ndarray,
    y_te_sk: np.ndarray,
    drug_mask_sk: np.ndarray,
    eval_sk: bool = True,
) -> dict:
    """Exact reproduction of exp9 eval_3benchmarks (LOLO, strict LOSO, SK-Mel-28)."""
    n_c = len(y_35)
    sc_lolo = np.zeros(n_c)
    pr_lolo = np.zeros(n_c, dtype=int)
    for lin in sorted(np.unique(lineages_35)):
        tr, te = lineages_35 != lin, lineages_35 == lin
        clf, mu, sd, keep, _ = exp7.fit_nested_grouped_logreg(X_35[tr], y_35[tr], lineages_35[tr])
        Xte_s = (X_35[te][:, keep] - mu[:, keep]) / sd[:, keep]
        sc_lolo[te] = clf.decision_function(Xte_s)
        pr_lolo[te] = clf.predict(Xte_s)

    sc_loso = np.zeros(n_c)
    pr_loso = np.zeros(n_c, dtype=int)
    for st in sorted(np.unique(studies_35)):
        tlins = set(lineages_35[studies_35 == st])
        tr = (studies_35 != st) & (~np.isin(lineages_35, list(tlins)))
        te = studies_35 == st
        clf, mu, sd, keep, _ = exp7.fit_nested_grouped_logreg(X_35[tr], y_35[tr], lineages_35[tr])
        Xte_s = (X_35[te][:, keep] - mu[:, keep]) / sd[:, keep]
        sc_loso[te] = clf.decision_function(Xte_s)
        pr_loso[te] = clf.predict(Xte_s)

    auc_bern = float(roc_auc_score(y_35[studies_35 == "Bernhardt2025"], sc_loso[studies_35 == "Bernhardt2025"]))
    auc_newey = float(roc_auc_score(y_35[studies_35 == "Newey2019"], sc_loso[studies_35 == "Newey2019"]))

    if eval_sk:
        clf_sk, mu_sk, sd_sk, keep_sk, _ = exp7.fit_nested_grouped_logreg(X_tr_sk, y_tr_sk, g_tr_sk)
        Xsk_s = (X_te_sk[:, keep_sk] - mu_sk[:, keep_sk]) / sd_sk[:, keep_sk]
        sc_sk = clf_sk.decision_function(Xsk_s)
        auc_sk8 = float(roc_auc_score(y_te_sk, sc_sk))
        auc_sk_drug4 = float(roc_auc_score(y_te_sk[drug_mask_sk], sc_sk[drug_mask_sk]))
    else:
        auc_sk8 = np.nan
        auc_sk_drug4 = np.nan

    return {
        "lolo_auroc": float(roc_auc_score(y_35, sc_lolo)),
        "lolo_bal_acc": float(balanced_accuracy_score(y_35, pr_lolo)),
        "loso_strict_auroc": float(roc_auc_score(y_35, sc_loso)),
        "loso_strict_bal_acc": float(balanced_accuracy_score(y_35, pr_loso)),
        "loso_bernhardt_auroc": auc_bern,
        "loso_newey_auroc": auc_newey,
        "skmel28_8run_auroc": auc_sk8,
        "skmel28_drug4_wt_vs_dr_conc": auc_sk_drug4,
    }


def _uniform_prior_pos180(is_il: bool) -> np.ndarray:
    """Uniform probability prior per position (1/19 if I=L else 1/20) across 9x20 PosAA180."""
    vec = np.zeros(180, dtype=float)
    valid_aas = [a for a in AA_LIST if not (is_il and a == "I")]
    prob = 1.0 / len(valid_aas)
    for p in range(9):
        for a in valid_aas:
            vec[p * 20 + AA_IDX[a]] = prob
    return vec


def _uniform_prior_coarse96() -> np.ndarray:
    """Uniform 1/16 probability prior per P4-P7 residue pair across 6x16 Coarse96."""
    return np.full(96, 1.0 / 16.0, dtype=float)


def build_entry_locus_features(
    entry_list: list[dict],
    mhc_lookup: dict[tuple[str, str], tuple[str, str, float]],
    is_il: bool,
    min_peps_gate: int = 20,
    shrink_k: float = 20.0,
) -> dict:
    """Build pooled, conditional A/B/C, weighted Delta(w_l mu_l), and unweighted Delta(mu_l) blocks.

    For unweighted Delta(mu_l), computes four explicit sparsity treatments:
      - ungated: raw Delta(mu_l) when w0_l, w1_l > 1e-10 (exp9 baseline)
      - gated20: Delta(mu_l) = 0 if min(n0_l, n1_l) < 20
      - shrunk_harm20: [n_harm / (n_harm + 20)] * Delta(mu_l)
      - sym_laplace20: symmetric-count Laplace smoothing using min(n0_l, n1_l) in both arms
        so the uniform prior cancels identically and zero count-difference leakage enters.
    All transforms are strictly within-contrast (zero cross-sample leakage).
    """
    N = len(entry_list)
    u180 = _uniform_prior_pos180(is_il)
    u96 = _uniform_prior_coarse96()

    out = {
        "pooled_180": np.zeros((N, 180)),
        "pooled_c96": np.zeros((N, 96)),
        "cond_abc_3col": np.zeros((N, 3)),
        "cond_abc_2col": np.zeros((N, 2)),
        "w0": np.zeros((N, 4)),
        "w1": np.zeros((N, 4)),
        "n0": np.zeros((N, 4), dtype=int),
        "n1": np.zeros((N, 4), dtype=int),
        # (N, 3, D)
        "mass_180": np.zeros((N, 3, 180)),
        "mass_c96": np.zeros((N, 3, 96)),
        "within_ungated_180": np.zeros((N, 3, 180)),
        "within_ungated_c96": np.zeros((N, 3, 96)),
        "within_gated20_180": np.zeros((N, 3, 180)),
        "within_gated20_c96": np.zeros((N, 3, 96)),
        "within_shrunk20_180": np.zeros((N, 3, 180)),
        "within_shrunk20_c96": np.zeros((N, 3, 96)),
        "within_symlaplace20_180": np.zeros((N, 3, 180)),
        "within_symlaplace20_c96": np.zeros((N, 3, 96)),
    }

    for i, e in enumerate(entry_list):
        seqs = [p.replace("I", "L") for p in e["peptides"]] if is_il else e["peptides"]
        fm = exp7.encode_9mer_features(seqs)
        f180 = fm["pos180"]
        fc96 = fm["coarse96"]
        q0, q1 = e["q0"], e["q1"]
        dq = e["dq"]

        out["pooled_180"][i] = dq @ f180
        out["pooled_c96"][i] = dq @ fc96

        lin = e["lineage"]
        P = len(e["peptides"])
        G = np.zeros((P, 4))
        for pi_p, p_orig in enumerate(e["peptides"]):
            _, best_l, best_aff = mhc_lookup.get((lin, p_orig), ("", "U", 50000.0))
            if best_aff <= 500.0 and best_l in LOC_IDX:
                G[pi_p, LOC_IDX[best_l]] = 1.0
            else:
                G[pi_p, 3] = 1.0

        w0 = q0 @ G
        w1 = q1 @ G
        n0 = ((q0 > 0)[:, None] * G).sum(axis=0).astype(int)
        n1 = ((q1 > 0)[:, None] * G).sum(axis=0).astype(int)
        out["w0"][i] = w0
        out["w1"][i] = w1
        out["n0"][i] = n0
        out["n1"][i] = n1

        # Conditional A/B/C shares (2 df: sum of A,B,C shares normalized to 1)
        w0_abc = w0[:3] / max(w0[:3].sum(), 1e-12)
        w1_abc = w1[:3] / max(w1[:3].sum(), 1e-12)
        dw_abc = w1_abc - w0_abc
        out["cond_abc_3col"][i] = dw_abc
        # Orthonormal Helmert 2-column basis of the 2-df simplex shift
        out["cond_abc_2col"][i, 0] = (dw_abc[0] - dw_abc[1]) / np.sqrt(2.0)
        out["cond_abc_2col"][i, 1] = (dw_abc[0] + dw_abc[1] - 2.0 * dw_abc[2]) / np.sqrt(6.0)

        m0_180 = (G * q0[:, None]).T @ f180
        m1_180 = (G * q1[:, None]).T @ f180
        m0_c96 = (G * q0[:, None]).T @ fc96
        m1_c96 = (G * q1[:, None]).T @ fc96

        for g_idx in range(3):
            out["mass_180"][i, g_idx] = m1_180[g_idx] - m0_180[g_idx]
            out["mass_c96"][i, g_idx] = m1_c96[g_idx] - m0_c96[g_idx]

            if w0[g_idx] > 1e-10 and w1[g_idx] > 1e-10:
                mu0_180 = m0_180[g_idx] / w0[g_idx]
                mu1_180 = m1_180[g_idx] / w1[g_idx]
                d180 = mu1_180 - mu0_180

                mu0_c96 = m0_c96[g_idx] / w0[g_idx]
                mu1_c96 = m1_c96[g_idx] / w1[g_idx]
                dc96 = mu1_c96 - mu0_c96

                out["within_ungated_180"][i, g_idx] = d180
                out["within_ungated_c96"][i, g_idx] = dc96

                c0, c1 = float(n0[g_idx]), float(n1[g_idx])
                c_min = min(c0, c1)
                if c_min >= min_peps_gate:
                    out["within_gated20_180"][i, g_idx] = d180
                    out["within_gated20_c96"][i, g_idx] = dc96

                n_harm = (2.0 * c0 * c1) / max(c0 + c1, 1e-12)
                lam = n_harm / (n_harm + shrink_k)
                out["within_shrunk20_180"][i, g_idx] = lam * d180
                out["within_shrunk20_c96"][i, g_idx] = lam * dc96

                mu0_lap180 = (c_min * mu0_180 + shrink_k * u180) / (c_min + shrink_k)
                mu1_lap180 = (c_min * mu1_180 + shrink_k * u180) / (c_min + shrink_k)
                out["within_symlaplace20_180"][i, g_idx] = mu1_lap180 - mu0_lap180

                mu0_lapc96 = (c_min * mu0_c96 + shrink_k * u96) / (c_min + shrink_k)
                mu1_lapc96 = (c_min * mu1_c96 + shrink_k * u96) / (c_min + shrink_k)
                out["within_symlaplace20_c96"][i, g_idx] = mu1_lapc96 - mu0_lapc96

    return out


def _select_pos_3x(arr_n3d: np.ndarray, cols: np.ndarray | None, loci_indices: tuple[int, ...] = (0, 1, 2)) -> np.ndarray:
    """Slice position columns from (N, 3, 180) or (N, 3, 96) and flatten across selected loci."""
    sub = arr_n3d[:, list(loci_indices), :]
    if cols is not None:
        sub = sub[:, :, cols]
    return sub.reshape(arr_n3d.shape[0], -1)


def run_task_a1_benchmark35(mhc_lookup: dict[tuple[str, str], tuple[str, str, float]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all Task A1 comparisons on the 35-contrast paired benchmark and SK-Mel-28."""
    entries = exp7.build_paired_shift_catalog()
    pert_active = [e for e in entries if e["bio_state"] in ("IFNg_Inflammatory", "MAPKi_Sensitive_Response")]
    assert len(pert_active) == 35

    # Verify exact match with processed_external_bridge/paired_35_contrasts_9mer_weights.tsv.gz
    df35 = pd.read_csv(EXT_BRIDGE_35, sep="\t")
    assert df35["contrast_id"].nunique() == 35
    max_w_diff = 0.0
    for e in pert_active:
        sub = df35[df35["contrast_id"] == e["contrast_id"]].sort_values("peptide")
        assert list(sub["peptide"]) == e["peptides"]
        max_w_diff = max(
            max_w_diff,
            float(np.max(np.abs(sub["q0"].values - e["q0"]))),
            float(np.max(np.abs(sub["q1"].values - e["q1"]))),
        )
    assert max_w_diff < 1e-12, f"Weight mismatch vs paired_35_contrasts_9mer_weights: {max_w_diff}"

    y_35 = np.array([1 if e["bio_state"] == "IFNg_Inflammatory" else 0 for e in pert_active])
    lineages_35 = np.array([e["lineage"] for e in pert_active])
    studies_35 = np.array([e["study"] for e in pert_active])

    b_entries = [
        e
        for e in entries
        if e["study"] == "Bernhardt2025"
        and e["bio_state"] in ("MAPKi_Sensitive_Response", "MAPKi_Resistant_NoResponse", "Mock_Control")
    ]
    train_b = [e for e in b_entries if e["lineage"] != "SKMEL28"]
    test_sk = [e for e in b_entries if e["lineage"] == "SKMEL28"]
    y_tr_sk = np.array([1 if e["bio_state"] == "MAPKi_Sensitive_Response" else 0 for e in train_b])
    g_tr_sk = np.array([e["lineage"] for e in train_b])
    y_te_sk = np.array([1 if e["bio_state"] == "MAPKi_Sensitive_Response" else 0 for e in test_sk])
    drug_mask_sk = np.array([e["is_drug_exposed"] == 1 for e in test_sk])

    rows: list[dict] = []
    sparsity_rows: list[dict] = []

    for coding_name, is_il in [("Isobaric_IL_Harmonized", True), ("Database_20AA", False)]:
        d_aa = 19 if is_il else 20
        m35 = build_entry_locus_features(pert_active, mhc_lookup, is_il)
        mtr = build_entry_locus_features(train_b, mhc_lookup, is_il)
        mte = build_entry_locus_features(test_sk, mhc_lookup, is_il)

        if coding_name == "Isobaric_IL_Harmonized":
            for e_list, m_d, cohort_tag in [
                (pert_active, m35, "Benchmark35"),
                (train_b, mtr, "SKMel28_Train"),
                (test_sk, mte, "SKMel28_Test"),
            ]:
                for idx_e, e in enumerate(e_list):
                    n0, n1 = m_d["n0"][idx_e], m_d["n1"][idx_e]
                    w0, w1 = m_d["w0"][idx_e], m_d["w1"][idx_e]
                    sparsity_rows.append(
                        {
                            "cohort_split": cohort_tag,
                            "contrast_id": e["contrast_id"],
                            "lineage": e["lineage"],
                            "bio_state": e["bio_state"],
                            "n0_A": int(n0[0]),
                            "n0_B": int(n0[1]),
                            "n0_C": int(n0[2]),
                            "n0_U": int(n0[3]),
                            "n1_A": int(n1[0]),
                            "n1_B": int(n1[1]),
                            "n1_C": int(n1[2]),
                            "n1_U": int(n1[3]),
                            "min_n_ABC": int(min(n0[0], n0[1], n0[2], n1[0], n1[1], n1[2])),
                            "w0_A": float(w0[0]),
                            "w0_B": float(w0[1]),
                            "w0_C": float(w0[2]),
                            "w1_A": float(w1[0]),
                            "w1_B": float(w1[1]),
                            "w1_C": float(w1[2]),
                        }
                    )

        nonsparse_33_mask = np.array(
            [min(m35["n0"][i, 0], m35["n0"][i, 1], m35["n0"][i, 2], m35["n1"][i, 0], m35["n1"][i, 1], m35["n1"][i, 2]) >= 20 for i in range(35)]
        )

        # Model specification list: (group, key, label, n_feats_nominal, X35, Xtr, Xte, run_n33_sens)
        specs = [
            # 1. Baselines
            ("1_Baseline", "Full_P1_P9", "Full 9-mer motif (P1-P9)", 9 * d_aa,
             m35["pooled_180"][:, COLS_FULL], mtr["pooled_180"][:, COLS_FULL], mte["pooled_180"][:, COLS_FULL], True),
            ("1_Baseline", "Cond_ABC_2df_exp9", "Cond. A/B/C locus shares (exp9 3-col, 2 df)", 2,
             m35["cond_abc_3col"], mtr["cond_abc_3col"], mte["cond_abc_3col"], True),
            ("1_Baseline", "Cond_ABC_2df_ortho", "Cond. A/B/C locus shares (ortho 2-col, 2 df)", 2,
             m35["cond_abc_2col"], mtr["cond_abc_2col"], mte["cond_abc_2col"], False),
            ("1_Baseline", "Pooled_Bulge_AA", "Pooled Bulge-AA (P4-P7)", 4 * d_aa,
             m35["pooled_180"][:, COLS_BULGE], mtr["pooled_180"][:, COLS_BULGE], mte["pooled_180"][:, COLS_BULGE], True),
            ("1_Baseline", "Pooled_Bulge_4c", "Pooled Bulge-4c (P4-P7 Coarse96)", 96,
             m35["pooled_c96"], mtr["pooled_c96"], mte["pooled_c96"], True),
            ("1_Baseline", "Pooled_NonAnchor", "Pooled Non-Anchors (P1, P3-P8)", 7 * d_aa,
             m35["pooled_180"][:, COLS_NONANCHOR], mtr["pooled_180"][:, COLS_NONANCHOR], mte["pooled_180"][:, COLS_NONANCHOR], False),
            ("1_Baseline", "Locus3x_Full_Weighted", f"Locus-stratified Full Weighted (3x{9*d_aa})", 3 * 9 * d_aa,
             _select_pos_3x(m35["mass_180"], COLS_FULL), _select_pos_3x(mtr["mass_180"], COLS_FULL), _select_pos_3x(mte["mass_180"], COLS_FULL), False),
            ("1_Baseline", "Locus3x_Full_Unweighted_Ungated", f"Locus-stratified Full Unweighted ungated (3x{9*d_aa})", 3 * 9 * d_aa,
             _select_pos_3x(m35["within_ungated_180"], COLS_FULL), _select_pos_3x(mtr["within_ungated_180"], COLS_FULL), _select_pos_3x(mte["within_ungated_180"], COLS_FULL), False),
            ("1_Baseline", "Locus3x_Full_Unweighted_Gated20", f"Locus-stratified Full Unweighted min20 (3x{9*d_aa})", 3 * 9 * d_aa,
             _select_pos_3x(m35["within_gated20_180"], COLS_FULL), _select_pos_3x(mtr["within_gated20_180"], COLS_FULL), _select_pos_3x(mte["within_gated20_180"], COLS_FULL), True),

            # 2. Weighted locus-stratified bulge Delta(w_l * mu_l^{P4-7})
            ("2_Weighted_3xBulge", "Locus3x_Bulge_AA_Weighted", f"3x Bulge-AA Weighted Delta(w*mu) ({3*4*d_aa}d)", 3 * 4 * d_aa,
             _select_pos_3x(m35["mass_180"], COLS_BULGE), _select_pos_3x(mtr["mass_180"], COLS_BULGE), _select_pos_3x(mte["mass_180"], COLS_BULGE), True),
            ("2_Weighted_3xBulge", "Locus3x_Bulge_4c_Weighted", "3x Bulge-4c Weighted Delta(w*mu) (288d)", 288,
             _select_pos_3x(m35["mass_c96"], None), _select_pos_3x(mtr["mass_c96"], None), _select_pos_3x(mte["mass_c96"], None), True),

            # 3. Unweighted locus-stratified bulge [Delta mu_A, Delta mu_B, Delta mu_C]
            ("3_Unweighted_3xBulge", "Locus3x_Bulge_AA_Unweighted_Gated20", f"3x Bulge-AA Unweighted min_peps>=20 ({3*4*d_aa}d)", 3 * 4 * d_aa,
             _select_pos_3x(m35["within_gated20_180"], COLS_BULGE), _select_pos_3x(mtr["within_gated20_180"], COLS_BULGE), _select_pos_3x(mte["within_gated20_180"], COLS_BULGE), True),
            ("3_Unweighted_3xBulge", "Locus3x_Bulge_AA_Unweighted_Ungated", f"3x Bulge-AA Unweighted ungated ({3*4*d_aa}d)", 3 * 4 * d_aa,
             _select_pos_3x(m35["within_ungated_180"], COLS_BULGE), _select_pos_3x(mtr["within_ungated_180"], COLS_BULGE), _select_pos_3x(mte["within_ungated_180"], COLS_BULGE), False),
            ("3_Unweighted_3xBulge", "Locus3x_Bulge_AA_Unweighted_Shrunk20", f"3x Bulge-AA Unweighted precision-shrunk k=20 ({3*4*d_aa}d)", 3 * 4 * d_aa,
             _select_pos_3x(m35["within_shrunk20_180"], COLS_BULGE), _select_pos_3x(mtr["within_shrunk20_180"], COLS_BULGE), _select_pos_3x(mte["within_shrunk20_180"], COLS_BULGE), False),
            ("3_Unweighted_3xBulge", "Locus3x_Bulge_AA_Unweighted_SymLaplace20", f"3x Bulge-AA Unweighted sym-Laplace k=20 ({3*4*d_aa}d)", 3 * 4 * d_aa,
             _select_pos_3x(m35["within_symlaplace20_180"], COLS_BULGE), _select_pos_3x(mtr["within_symlaplace20_180"], COLS_BULGE), _select_pos_3x(mte["within_symlaplace20_180"], COLS_BULGE), False),

            ("3_Unweighted_3xBulge", "Locus3x_Bulge_4c_Unweighted_Gated20", "3x Bulge-4c Unweighted min_peps>=20 (288d)", 288,
             _select_pos_3x(m35["within_gated20_c96"], None), _select_pos_3x(mtr["within_gated20_c96"], None), _select_pos_3x(mte["within_gated20_c96"], None), True),
            ("3_Unweighted_3xBulge", "Locus3x_Bulge_4c_Unweighted_Ungated", "3x Bulge-4c Unweighted ungated (288d)", 288,
             _select_pos_3x(m35["within_ungated_c96"], None), _select_pos_3x(mtr["within_ungated_c96"], None), _select_pos_3x(mte["within_ungated_c96"], None), False),
            ("3_Unweighted_3xBulge", "Locus3x_Bulge_4c_Unweighted_Shrunk20", "3x Bulge-4c Unweighted precision-shrunk k=20 (288d)", 288,
             _select_pos_3x(m35["within_shrunk20_c96"], None), _select_pos_3x(mtr["within_shrunk20_c96"], None), _select_pos_3x(mte["within_shrunk20_c96"], None), False),
            ("3_Unweighted_3xBulge", "Locus3x_Bulge_4c_Unweighted_SymLaplace20", "3x Bulge-4c Unweighted sym-Laplace k=20 (288d)", 288,
             _select_pos_3x(m35["within_symlaplace20_c96"], None), _select_pos_3x(mtr["within_symlaplace20_c96"], None), _select_pos_3x(mte["within_symlaplace20_c96"], None), False),

            # 3b. A+C only (dropping sparse HLA-B channel completely)
            ("3_Unweighted_3xBulge", "Locus2x_AC_Bulge_AA_Unweighted", f"2x (HLA-A,C) Bulge-AA Unweighted ({2*4*d_aa}d)", 2 * 4 * d_aa,
             _select_pos_3x(m35["within_gated20_180"], COLS_BULGE, (0, 2)), _select_pos_3x(mtr["within_gated20_180"], COLS_BULGE, (0, 2)), _select_pos_3x(mte["within_gated20_180"], COLS_BULGE, (0, 2)), False),
            ("3_Unweighted_3xBulge", "Locus2x_AC_Bulge_4c_Unweighted", "2x (HLA-A,C) Bulge-4c Unweighted (192d)", 192,
             _select_pos_3x(m35["within_gated20_c96"], None, (0, 2)), _select_pos_3x(mtr["within_gated20_c96"], None, (0, 2)), _select_pos_3x(mte["within_gated20_c96"], None, (0, 2)), False),

            # 4. Single-locus unweighted bulge sensors
            ("4_SingleLocus_Bulge", "Within_HLA_A_Bulge_AA", f"Within-HLA-A Bulge-AA ({4*d_aa}d)", 4 * d_aa,
             _select_pos_3x(m35["within_gated20_180"], COLS_BULGE, (0,)), _select_pos_3x(mtr["within_gated20_180"], COLS_BULGE, (0,)), _select_pos_3x(mte["within_gated20_180"], COLS_BULGE, (0,)), True),
            ("4_SingleLocus_Bulge", "Within_HLA_B_Bulge_AA_Gated20", f"Within-HLA-B Bulge-AA min_peps>=20 ({4*d_aa}d)", 4 * d_aa,
             _select_pos_3x(m35["within_gated20_180"], COLS_BULGE, (1,)), _select_pos_3x(mtr["within_gated20_180"], COLS_BULGE, (1,)), _select_pos_3x(mte["within_gated20_180"], COLS_BULGE, (1,)), True),
            ("4_SingleLocus_Bulge", "Within_HLA_B_Bulge_AA_Shrunk20", f"Within-HLA-B Bulge-AA shrunk k=20 ({4*d_aa}d)", 4 * d_aa,
             _select_pos_3x(m35["within_shrunk20_180"], COLS_BULGE, (1,)), _select_pos_3x(mtr["within_shrunk20_180"], COLS_BULGE, (1,)), _select_pos_3x(mte["within_shrunk20_180"], COLS_BULGE, (1,)), False),
            ("4_SingleLocus_Bulge", "Within_HLA_C_Bulge_AA", f"Within-HLA-C Bulge-AA ({4*d_aa}d)", 4 * d_aa,
             _select_pos_3x(m35["within_gated20_180"], COLS_BULGE, (2,)), _select_pos_3x(mtr["within_gated20_180"], COLS_BULGE, (2,)), _select_pos_3x(mte["within_gated20_180"], COLS_BULGE, (2,)), True),
            ("4_SingleLocus_Bulge", "Within_HLA_A_Bulge_4c", "Within-HLA-A Bulge-4c (96d)", 96,
             _select_pos_3x(m35["within_gated20_c96"], None, (0,)), _select_pos_3x(mtr["within_gated20_c96"], None, (0,)), _select_pos_3x(mte["within_gated20_c96"], None, (0,)), False),
            ("4_SingleLocus_Bulge", "Within_HLA_B_Bulge_4c_Gated20", "Within-HLA-B Bulge-4c min_peps>=20 (96d)", 96,
             _select_pos_3x(m35["within_gated20_c96"], None, (1,)), _select_pos_3x(mtr["within_gated20_c96"], None, (1,)), _select_pos_3x(mte["within_gated20_c96"], None, (1,)), False),
            ("4_SingleLocus_Bulge", "Within_HLA_C_Bulge_4c", "Within-HLA-C Bulge-4c (96d)", 96,
             _select_pos_3x(m35["within_gated20_c96"], None, (2,)), _select_pos_3x(mtr["within_gated20_c96"], None, (2,)), _select_pos_3x(mte["within_gated20_c96"], None, (2,)), False),

            # 5. Concatenated [Cond. A/B/C, 3x Unweighted Bulge-AA] & Locus-stratified Non-Anchors
            ("5_Concat_and_NonAnchor", "CondABC_plus_3xBulgeAA_Unweighted_Gated20", f"Cond. A/B/C (2df) + 3x Unweighted Bulge-AA min20 ({2+3*4*d_aa}d)", 2 + 3 * 4 * d_aa,
             np.hstack([m35["cond_abc_2col"], _select_pos_3x(m35["within_gated20_180"], COLS_BULGE)]),
             np.hstack([mtr["cond_abc_2col"], _select_pos_3x(mtr["within_gated20_180"], COLS_BULGE)]),
             np.hstack([mte["cond_abc_2col"], _select_pos_3x(mte["within_gated20_180"], COLS_BULGE)]), True),
            ("5_Concat_and_NonAnchor", "CondABC_3col_plus_3xBulgeAA_Unweighted_Gated20", f"Cond. A/B/C (3col) + 3x Unweighted Bulge-AA min20 ({2+3*4*d_aa}d)", 2 + 3 * 4 * d_aa,
             np.hstack([m35["cond_abc_3col"], _select_pos_3x(m35["within_gated20_180"], COLS_BULGE)]),
             np.hstack([mtr["cond_abc_3col"], _select_pos_3x(mtr["within_gated20_180"], COLS_BULGE)]),
             np.hstack([mte["cond_abc_3col"], _select_pos_3x(mte["within_gated20_180"], COLS_BULGE)]), False),
            ("5_Concat_and_NonAnchor", "CondABC_plus_3xBulgeAA_Unweighted_Shrunk20", f"Cond. A/B/C (2df) + 3x Unweighted Bulge-AA shrunk20 ({2+3*4*d_aa}d)", 2 + 3 * 4 * d_aa,
             np.hstack([m35["cond_abc_2col"], _select_pos_3x(m35["within_shrunk20_180"], COLS_BULGE)]),
             np.hstack([mtr["cond_abc_2col"], _select_pos_3x(mtr["within_shrunk20_180"], COLS_BULGE)]),
             np.hstack([mte["cond_abc_2col"], _select_pos_3x(mte["within_shrunk20_180"], COLS_BULGE)]), False),
            ("5_Concat_and_NonAnchor", "Locus3x_NonAnchor_Weighted", f"3x Non-Anchors (P1,P3-P8) Weighted ({3*7*d_aa}d)", 3 * 7 * d_aa,
             _select_pos_3x(m35["mass_180"], COLS_NONANCHOR), _select_pos_3x(mtr["mass_180"], COLS_NONANCHOR), _select_pos_3x(mte["mass_180"], COLS_NONANCHOR), True),
            ("5_Concat_and_NonAnchor", "Locus3x_NonAnchor_Unweighted_Gated20", f"3x Non-Anchors (P1,P3-P8) Unweighted min20 ({3*7*d_aa}d)", 3 * 7 * d_aa,
             _select_pos_3x(m35["within_gated20_180"], COLS_NONANCHOR), _select_pos_3x(mtr["within_gated20_180"], COLS_NONANCHOR), _select_pos_3x(mte["within_gated20_180"], COLS_NONANCHOR), True),
            ("5_Concat_and_NonAnchor", "Locus3x_NonAnchor_Unweighted_Shrunk20", f"3x Non-Anchors (P1,P3-P8) Unweighted shrunk20 ({3*7*d_aa}d)", 3 * 7 * d_aa,
             _select_pos_3x(m35["within_shrunk20_180"], COLS_NONANCHOR), _select_pos_3x(mtr["within_shrunk20_180"], COLS_NONANCHOR), _select_pos_3x(mte["within_shrunk20_180"], COLS_NONANCHOR), False),
        ]

        for grp, key, label, n_feat, X35, Xtr, Xte, do_n33 in specs:
            res = eval_3benchmarks_exact(
                X35, y_35, lineages_35, studies_35, Xtr, y_tr_sk, g_tr_sk, Xte, y_te_sk, drug_mask_sk, eval_sk=True
            )
            rows.append(
                {
                    "benchmark_scope": "Full35_16Lineages",
                    "sequence_coding": coding_name,
                    "group": grp,
                    "model_key": key,
                    "label": label,
                    "n_contrasts": 35,
                    "nominal_features": n_feat,
                    **res,
                }
            )
            if do_n33:
                res33 = eval_3benchmarks_exact(
                    X35[nonsparse_33_mask],
                    y_35[nonsparse_33_mask],
                    lineages_35[nonsparse_33_mask],
                    studies_35[nonsparse_33_mask],
                    Xtr,
                    y_tr_sk,
                    g_tr_sk,
                    Xte,
                    y_te_sk,
                    drug_mask_sk,
                    eval_sk=False,
                )
                rows.append(
                    {
                        "benchmark_scope": "NonSparse33_min20_15Lineages",
                        "sequence_coding": coding_name,
                        "group": grp,
                        "model_key": key,
                        "label": label,
                        "n_contrasts": int(nonsparse_33_mask.sum()),
                        "nominal_features": n_feat,
                        **res33,
                    }
                )

    return pd.DataFrame(rows), pd.DataFrame(sparsity_rows)


def run_task_a1_newey(mhc_lookup: dict[tuple[str, str], tuple[str, str, float]]) -> pd.DataFrame:
    """Test whether 3x Bulge (weighted & unweighted) improves Cross-PDO vs Within-PDO decoding on Newey (n=34)."""
    samps, _, p9 = exp7.build_newey_rungs()
    assert len(samps) == 34
    y = (samps["condition"] == "IFNg").astype(int).values
    groups = samps["organoid"].values
    org_list = sorted(np.unique(groups))

    # Build per-sample matrices directly from p9 grouped by sample_id
    sid_list = samps["sample_id"].tolist()
    sid_to_row = {s: i for i, s in enumerate(sid_list)}
    org_of_row = samps["organoid"].tolist()

    # Pre-collect per-sample peptides and intensities
    sample_peps: list[tuple[list[str], np.ndarray, str]] = [([], np.array([]), "")] * len(sid_list)
    for sid, grp in p9.groupby("sample_id"):
        r = sid_to_row[sid]
        agg = grp.groupby("peptide", as_index=False)["intensity"].sum()
        peps_s = agg["peptide"].tolist()
        w_s = agg["intensity"].values.astype(float)
        q_s = w_s / w_s.sum()
        sample_peps[r] = (peps_s, q_s, org_of_row[r])

    def eval_newey_rep(X: np.ndarray) -> dict:
        y_true_all, y_pred_all, y_score_all = [], [], []
        per_org_ba, per_org_auc = [], []
        for held in org_list:
            tr, te = groups != held, groups == held
            clf, mu, sd, keep, _ = exp7.fit_nested_grouped_logreg(X[tr], y[tr], groups[tr])
            Xte = (X[te][:, keep] - mu[:, keep]) / sd[:, keep]
            yt = y[te]
            yp = clf.predict(Xte)
            ys = clf.decision_function(Xte)
            y_true_all.extend(yt)
            y_pred_all.extend(yp)
            y_score_all.extend(ys)
            per_org_ba.append(float(balanced_accuracy_score(yt, yp)))
            per_org_auc.append(float(roc_auc_score(yt, ys)))
        mean_c, worst_c = exp7._paired_concordance_nested(X, y, groups)
        return {
            "cross_pdo_pooled_bal_acc": float(balanced_accuracy_score(y_true_all, y_pred_all)),
            "cross_pdo_pooled_auroc": float(roc_auc_score(y_true_all, y_score_all)),
            "cross_pdo_mean_org_bal_acc": float(np.mean(per_org_ba)),
            "cross_pdo_mean_within_org_auroc": float(np.mean(per_org_auc)),
            "within_pdo_paired_concordance": mean_c,
            "within_pdo_paired_worst_org": worst_c,
        }

    rows: list[dict] = []
    for coding_name, is_il in [("Isobaric_IL_Harmonized", True), ("Database_20AA", False)]:
        d_aa = 19 if is_il else 20
        N = len(sid_list)
        pool_180 = np.zeros((N, 180))
        pool_c96 = np.zeros((N, 96))
        cond_abc_3 = np.zeros((N, 3))
        cond_abc_2 = np.zeros((N, 2))
        mass_180 = np.zeros((N, 3, 180))
        mass_c96 = np.zeros((N, 3, 96))
        within_180 = np.zeros((N, 3, 180))
        within_c96 = np.zeros((N, 3, 96))

        for r, (peps_s, q_s, org) in enumerate(sample_peps):
            seqs = [p.replace("I", "L") for p in peps_s] if is_il else peps_s
            fm = exp7.encode_9mer_features(seqs)
            f180, fc96 = fm["pos180"], fm["coarse96"]
            pool_180[r] = q_s @ f180
            pool_c96[r] = q_s @ fc96

            G = np.zeros((len(peps_s), 4))
            for pi_p, p_orig in enumerate(peps_s):
                _, best_l, best_aff = mhc_lookup.get((org, p_orig), ("", "U", 50000.0))
                if best_aff <= 500.0 and best_l in LOC_IDX:
                    G[pi_p, LOC_IDX[best_l]] = 1.0
                else:
                    G[pi_p, 3] = 1.0
            w = q_s @ G
            w_abc = w[:3] / max(w[:3].sum(), 1e-12)
            cond_abc_3[r] = w_abc
            cond_abc_2[r, 0] = (w_abc[0] - w_abc[1]) / np.sqrt(2.0)
            cond_abc_2[r, 1] = (w_abc[0] + w_abc[1] - 2.0 * w_abc[2]) / np.sqrt(6.0)

            m180 = (G * q_s[:, None]).T @ f180
            mc96 = (G * q_s[:, None]).T @ fc96
            for g_idx in range(3):
                mass_180[r, g_idx] = m180[g_idx]
                mass_c96[r, g_idx] = mc96[g_idx]
                if w[g_idx] > 1e-10:
                    within_180[r, g_idx] = m180[g_idx] / w[g_idx]
                    within_c96[r, g_idx] = mc96[g_idx] / w[g_idx]

        specs = [
            ("Pooled_Full_P1_P9", "Pooled Full (P1-P9)", 9 * d_aa, pool_180[:, COLS_FULL]),
            ("Pooled_Bulge_AA", "Pooled Bulge-AA (P4-P7)", 4 * d_aa, pool_180[:, COLS_BULGE]),
            ("Pooled_Bulge_4c", "Pooled Bulge-4c (Coarse96)", 96, pool_c96),
            ("Pooled_NonAnchor", "Pooled Non-Anchors (P1, P3-P8)", 7 * d_aa, pool_180[:, COLS_NONANCHOR]),
            ("Cond_ABC_2df", "Cond. A/B/C locus shares (2 df)", 2, cond_abc_2),
            ("Locus3x_Full_Weighted", f"3x Full Weighted (3x{9*d_aa})", 3 * 9 * d_aa, _select_pos_3x(mass_180, COLS_FULL)),
            ("Locus3x_Full_Unweighted", f"3x Full Unweighted (3x{9*d_aa})", 3 * 9 * d_aa, _select_pos_3x(within_180, COLS_FULL)),
            ("Locus3x_Bulge_AA_Weighted", f"3x Bulge-AA Weighted ({3*4*d_aa}d)", 3 * 4 * d_aa, _select_pos_3x(mass_180, COLS_BULGE)),
            ("Locus3x_Bulge_4c_Weighted", "3x Bulge-4c Weighted (288d)", 288, _select_pos_3x(mass_c96, None)),
            ("Locus3x_Bulge_AA_Unweighted", f"3x Bulge-AA Unweighted ({3*4*d_aa}d)", 3 * 4 * d_aa, _select_pos_3x(within_180, COLS_BULGE)),
            ("Locus3x_Bulge_4c_Unweighted", "3x Bulge-4c Unweighted (288d)", 288, _select_pos_3x(within_c96, None)),
            ("Within_HLA_A_Bulge_AA", f"Within-HLA-A Bulge-AA ({4*d_aa}d)", 4 * d_aa, _select_pos_3x(within_180, COLS_BULGE, (0,))),
            ("Within_HLA_B_Bulge_AA", f"Within-HLA-B Bulge-AA ({4*d_aa}d)", 4 * d_aa, _select_pos_3x(within_180, COLS_BULGE, (1,))),
            ("Within_HLA_C_Bulge_AA", f"Within-HLA-C Bulge-AA ({4*d_aa}d)", 4 * d_aa, _select_pos_3x(within_180, COLS_BULGE, (2,))),
            ("Within_HLA_A_Bulge_4c", "Within-HLA-A Bulge-4c (96d)", 96, _select_pos_3x(within_c96, None, (0,))),
            ("Within_HLA_B_Bulge_4c", "Within-HLA-B Bulge-4c (96d)", 96, _select_pos_3x(within_c96, None, (1,))),
            ("Within_HLA_C_Bulge_4c", "Within-HLA-C Bulge-4c (96d)", 96, _select_pos_3x(within_c96, None, (2,))),
            ("CondABC_plus_3xBulgeAA_Unweighted", f"Cond. A/B/C + 3x Unweighted Bulge-AA ({2+3*4*d_aa}d)", 2 + 3 * 4 * d_aa,
             np.hstack([cond_abc_2, _select_pos_3x(within_180, COLS_BULGE)])),
            ("Locus3x_NonAnchor_Weighted", f"3x Non-Anchors Weighted ({3*7*d_aa}d)", 3 * 7 * d_aa, _select_pos_3x(mass_180, COLS_NONANCHOR)),
            ("Locus3x_NonAnchor_Unweighted", f"3x Non-Anchors Unweighted ({3*7*d_aa}d)", 3 * 7 * d_aa, _select_pos_3x(within_180, COLS_NONANCHOR)),
        ]
        for key, label, n_feat, X in specs:
            metrics = eval_newey_rep(X)
            rows.append(
                {
                    "sequence_coding": coding_name,
                    "model_key": key,
                    "label": label,
                    "n_samples": N,
                    "nominal_features": n_feat,
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


# =============================================================================
# TASK A2: Within-Exact-HLA-Allele Control for Figure 1D (8 Contrasts)
# =============================================================================
def _safe_r2(x: np.ndarray, y: np.ndarray, min_n: int = 10) -> float:
    if len(x) < min_n or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan
    r, _ = stats.pearsonr(x, y)
    return float(r * r)


def _sibling_metrics_for_df(df: pd.DataFrame, group_col: str | list[str]) -> tuple[int, float, int, float, float]:
    """Return (n_groups_ge2, frac_groups_gt2x, n_pairs, frac_pairs_gt2x, median_abs_pair_diff)."""
    if len(df) == 0:
        return 0, np.nan, 0, np.nan, np.nan
    n_groups = 0
    n_groups_gt2x = 0
    pair_diffs: list[float] = []
    for _, grp in df.groupby(group_col, sort=False):
        vals = grp["dPep"].values
        m = len(vals)
        if m < 2:
            continue
        n_groups += 1
        if float(vals.max() - vals.min()) > 1.0:
            n_groups_gt2x += 1
        for i in range(m):
            for j in range(i + 1, m):
                pair_diffs.append(abs(float(vals[i] - vals[j])))
    n_pairs = len(pair_diffs)
    if n_pairs == 0:
        return 0, np.nan, 0, np.nan, np.nan
    arr = np.asarray(pair_diffs, dtype=float)
    return (
        int(n_groups),
        float(n_groups_gt2x / n_groups) if n_groups > 0 else np.nan,
        int(n_pairs),
        float((arr > 1.0).mean()),
        float(np.median(arr)),
    )


def _same_allele_protein_level(df: pd.DataFrame) -> tuple[int, float, int, float, int, float, float]:
    """Compute both protein-level (genes having >=1 same-allele pair) and (gene, allele) cluster-level >2x."""
    if len(df) == 0:
        return 0, np.nan, 0, np.nan, 0, np.nan, np.nan
    # Cluster level: (gene, hla_allele) with >=2 peptides
    n_clust, frac_clust, n_pairs, frac_pairs, med_diff = _sibling_metrics_for_df(df, ["gene", "hla_allele"])
    # Protein level: genes that have at least one (gene, hla_allele) cluster with >=2 peptides
    genes_with_same_al: dict[str, bool] = {}
    for (g, _al), grp in df.groupby(["gene", "hla_allele"], sort=False):
        if len(grp) < 2:
            continue
        div = float(grp["dPep"].max() - grp["dPep"].min()) > 1.0
        genes_with_same_al[g] = genes_with_same_al.get(g, False) or div
    n_prot = len(genes_with_same_al)
    frac_prot = float(np.mean(list(genes_with_same_al.values()))) if n_prot > 0 else np.nan
    return n_prot, frac_prot, n_clust, frac_clust, n_pairs, frac_pairs, med_diff


def _cross_locus_ba_metrics(df: pd.DataFrame) -> tuple[int, int, float, float, float, float]:
    """Compute cross-locus B vs A sibling pair divergence metrics."""
    ab = df[df["locus"].isin(["HLA-A", "HLA-B"])]
    n_genes = 0
    genes_max_gt2x = 0
    genes_mean_gt2x = 0
    gene_signed_ba: list[float] = []
    pair_abs_diffs: list[float] = []
    for _, grp in ab.groupby("gene", sort=False):
        a_vals = grp.loc[grp["locus"] == "HLA-A", "dPep"].values
        b_vals = grp.loc[grp["locus"] == "HLA-B", "dPep"].values
        if len(a_vals) == 0 or len(b_vals) == 0:
            continue
        n_genes += 1
        diffs_signed = [float(bv - av) for bv in b_vals for av in a_vals]
        diffs_abs = [abs(x) for x in diffs_signed]
        pair_abs_diffs.extend(diffs_abs)
        gene_signed_ba.append(float(np.mean(diffs_signed)))
        if max(diffs_abs) > 1.0:
            genes_max_gt2x += 1
        if abs(float(b_vals.mean() - a_vals.mean())) > 1.0:
            genes_mean_gt2x += 1
    if n_genes == 0 or not pair_abs_diffs:
        return 0, 0, np.nan, np.nan, np.nan, np.nan
    arr = np.asarray(pair_abs_diffs, dtype=float)
    return (
        int(n_genes),
        int(len(arr)),
        float(genes_max_gt2x / n_genes),
        float(genes_mean_gt2x / n_genes),
        float((arr > 1.0).mean()),
        float(np.mean(gene_signed_ba)),
    )


def _cross_locus_any_metrics(df: pd.DataFrame) -> tuple[int, int, float, float]:
    """Compute cross-locus (any distinct A/B/C loci) sibling pair divergence metrics."""
    sub = df[df["locus"].isin(["HLA-A", "HLA-B", "HLA-C"])]
    n_genes = 0
    genes_gt2x = 0
    pair_diffs: list[float] = []
    for _, grp in sub.groupby("gene", sort=False):
        if grp["locus"].nunique() < 2:
            continue
        vals = grp["dPep"].values
        locs = grp["locus"].values
        g_diffs = [
            abs(float(vals[i] - vals[j]))
            for i in range(len(vals))
            for j in range(i + 1, len(vals))
            if locs[i] != locs[j]
        ]
        if not g_diffs:
            continue
        n_genes += 1
        if max(g_diffs) > 1.0:
            genes_gt2x += 1
        pair_diffs.extend(g_diffs)
    if not pair_diffs:
        return 0, 0, np.nan, np.nan
    arr = np.asarray(pair_diffs, dtype=float)
    return int(n_genes), int(len(arr)), float(genes_gt2x / n_genes), float((arr > 1.0).mean())


def load_8_fig1d_contrasts(
    mhc_lookup: dict[tuple[str, str], tuple[str, str, float]],
) -> list[tuple[str, str, pd.DataFrame, float]]:
    """Build exact Figure 1D peptide+proteome tables with 4-digit allele calls and baseline/overall abundance."""
    fdir = REPO / "data/processed/salvage_followup"
    sk5_non9 = pd.read_csv(SKMEL5_NON9_CACHE, sep="\t")
    sk5_non9_map = {str(r.peptide): (str(r.best_allele), float(r.affinity_nM)) for r in sk5_non9.itertuples(index=False)}

    contrasts: list[tuple[str, str, pd.DataFrame, float]] = []

    # 1-5: exp1 contrasts (ITO57T, ITO58M, ITO66T, UWB1.289, A375 TGFb)
    exp1_specs = [
        ("ITO57T", "IFNG", "ITO57T", REPO / "data/processed/visibility_mhc1tip_gene_unique/pdo",
         REPO / "data/processed/visibility_binding/gene_unique/pdo57t_best.tsv.gz"),
        ("ITO58M", "IFNG", "ITO58M", REPO / "data/processed/visibility_mhc1tip_gene_unique/pdo",
         REPO / "data/processed/visibility_binding/gene_unique/pdo58m_best.tsv.gz"),
        ("ITO66T", "IFNG", "ITO66T", REPO / "data/processed/visibility_mhc1tip_gene_unique/pdo",
         REPO / "data/processed/visibility_binding/gene_unique/pdo66t_best.tsv.gz"),
        ("UWB1.289", "IFNG", "UWB.1_289", REPO / "data/processed/visibility_replication/chong2018_gene_unique",
         REPO / "data/processed/visibility_binding/gene_unique/chong2018_best.tsv.gz"),
        ("A375 TGFb", "TGFB", "A375", REPO / "data/processed/visibility_mhc1tip_gene_unique/a375",
         REPO / "data/processed/visibility_binding/a375_c1601_best.tsv.gz"),
    ]
    for label, trt, bg_raw, pdir, bfile in exp1_specs:
        samps = pd.read_csv(pdir / "samples.tsv", sep="\t")
        samps = samps[(samps["included"] == True) & (samps["background"] == bg_raw)]
        peps = pd.read_csv(pdir / "peptides.tsv.gz", sep="\t")
        prots = pd.read_csv(pdir / "proteins.tsv.gz", sep="\t")
        bdf = pd.read_csv(bfile, sep="\t").drop_duplicates("peptide")[["peptide", "allele", "affinity_nM"]]

        ctrl_pep = samps[(samps["modality"] == "peptide") & (samps["condition"] == "control")]["sample_id"].tolist()
        trt_pep = samps[(samps["modality"] == "peptide") & (samps["condition"] == trt)]["sample_id"].tolist()
        ctrl_prot = samps[(samps["modality"] == "protein") & (samps["condition"] == "control")]["sample_id"].tolist()
        trt_prot = samps[(samps["modality"] == "protein") & (samps["condition"] == trt)]["sample_id"].tolist()

        psub = peps[peps["sample_id"].isin(ctrl_pep + trt_pep) & (peps["intensity"] > 0)].copy()
        psub["l2"] = psub["log2_abundance"] if "log2_abundance" in psub.columns else np.log2(psub["intensity"])

        rep_sd_c = psub[psub["sample_id"].isin(ctrl_pep)].groupby("peptide")["l2"].std().dropna()
        rep_sd_t = psub[psub["sample_id"].isin(trt_pep)].groupby("peptide")["l2"].std().dropna()
        exp_noise_sd = float(
            np.sqrt((rep_sd_c.median() ** 2) / len(ctrl_pep) + (rep_sd_t.median() ** 2) / len(trt_pep)) * np.sqrt(2.0)
        )

        p0 = psub[psub["sample_id"].isin(ctrl_pep)].groupby(["peptide", "gene"]).agg(pep0=("l2", "mean"), n0=("l2", "count"))
        p1 = psub[psub["sample_id"].isin(trt_pep)].groupby(["peptide", "gene"]).agg(pep1=("l2", "mean"), n1=("l2", "count"))
        pm = p0.join(p1, how="outer").reset_index()
        pm["n0"] = pm["n0"].fillna(0).astype(int)
        pm["n1"] = pm["n1"].fillna(0).astype(int)
        pm = pm[pm["gene"].notna() & (pm["gene"] != "") & (~pm["gene"].str.contains(";"))]

        pr_sub = prots[prots["sample_id"].isin(ctrl_prot + trt_prot) & np.isfinite(prots["log2_abundance"])]
        pr0 = pr_sub[pr_sub["sample_id"].isin(ctrl_prot)].groupby("gene").agg(prot0=("log2_abundance", "mean"), pn0=("log2_abundance", "count"))
        pr1 = pr_sub[pr_sub["sample_id"].isin(trt_prot)].groupby("gene").agg(prot1=("log2_abundance", "mean"), pn1=("log2_abundance", "count"))
        prm = pr0.join(pr1, how="inner")
        prm = prm[(prm["pn0"] >= int(np.ceil(2 * len(ctrl_prot) / 3))) & (prm["pn1"] >= int(np.ceil(2 * len(trt_prot) / 3)))].copy()
        prm["dProt"] = prm["prot1"] - prm["prot0"]

        df = pm.merge(prm.reset_index()[["gene", "dProt"]], on="gene", how="inner")
        surv = df[(df["n0"] >= int(np.ceil(2 * len(ctrl_pep) / 3))) & (df["n1"] >= int(np.ceil(2 * len(trt_pep) / 3)))].copy()
        surv["dPep"] = surv["pep1"] - surv["pep0"]
        surv["abund_base"] = surv["pep0"]
        surv["abund_overall"] = 0.5 * (surv["pep0"] + surv["pep1"])
        surv = surv.merge(bdf, on="peptide", how="left")
        surv["hla_allele"] = surv["allele"].astype(str)
        surv["hla_valid"] = surv["hla_allele"].str.match(r"^HLA-[ABC]\*\d{2}:\d{2}$")
        surv["is_binder_500"] = surv["hla_valid"] & (surv["affinity_nM"] <= 500.0)
        surv["locus"] = np.where(surv["hla_valid"], "HLA-" + surv["hla_allele"].str.extract(r"^HLA-([ABC])")[0], "Unassigned")
        contrasts.append((label, "MHCflurry_all_lengths", surv, exp_noise_sd))

    # 6-7: MaMel 24h & 72h (Bernhardt 2025 Table4)
    b_pep = pd.read_csv(fdir / "bernhardt2025_psilac_peptides.tsv.gz", sep="\t")
    b_prot = pd.read_csv(fdir / "bernhardt2025_mamel63a_ifng_proteome.tsv.gz", sep="\t")
    for tag, th, pcol, label in [
        ("Treat_T1", 24, "prot_l2fc_ifng_24h", "MaMel 24h"),
        ("Treat_T2", 72, "prot_l2fc_ifng_72h", "MaMel 72h"),
    ]:
        sub = b_pep[(b_pep["table"] == "Table4") & (b_pep["experiment_tag"] == tag) & (b_pep["ratio_reliable"] == 1)].copy()
        sub = sub.dropna(subset=["l2fc_trt_vs_ref"]).merge(b_prot[["gene", pcol]].dropna(), on="gene", how="inner")
        sub["dPep"] = sub["l2fc_trt_vs_ref"].astype(float)
        sub["dProt"] = sub[pcol].astype(float)
        sub["abund_base"] = np.log2(sub["intensity_ref_pulse"].astype(float))
        sub["abund_overall"] = np.log2(sub["intensity_total"].astype(float))
        sub["hla_allele"] = sub["hla_allele"].astype(str)
        sub["hla_valid"] = sub["hla_allele"].str.match(r"^HLA-[ABC]\*\d{2}:\d{2}$")
        # For MaMel, author already filtered HLA binders; also store MHCflurry affinity when 9mer cached
        sub["affinity_nM"] = [mhc_lookup.get(("MAMEL63A", str(p)), ("", "", np.nan))[2] for p in sub["peptide"]]
        sub["is_binder_500"] = sub["hla_valid"] & (sub["affinity_nM"].isna() | (sub["affinity_nM"] <= 500.0))
        sub["locus"] = np.where(sub["hla_valid"], "HLA-" + sub["hla_allele"].str.extract(r"^HLA-([ABC])")[0], "Unassigned")
        contrasts.append((label, "Author_4digit_HLA", sub, np.nan))

    # 8: SKMEL5 MEKi (Stopfer 2022 sd01_8)
    s_pep = pd.read_csv(fdir / "stopfer2022_peptides.tsv.gz", sep="\t")
    sk5_om = pd.read_csv(fdir / "stopfer2022_skmel5_multiomics.tsv.gz", sep="\t")
    sk5_p = s_pep[s_pep["tab"] == "sd01_8"].copy()
    sk5_p["l2"] = np.log2(sk5_p["intensity"])
    rep_sd_c5 = sk5_p[sk5_p["condition"] == "DMSO"].groupby("peptide")["l2"].std().dropna()
    rep_sd_t5 = sk5_p[sk5_p["condition"] == "Binimetinib"].groupby("peptide")["l2"].std().dropna()
    n_c5 = sk5_p[sk5_p["condition"] == "DMSO"]["sample_id"].nunique()
    n_t5 = sk5_p[sk5_p["condition"] == "Binimetinib"]["sample_id"].nunique()
    exp_noise_sk5 = float(np.sqrt((rep_sd_c5.median() ** 2) / n_c5 + (rep_sd_t5.median() ** 2) / n_t5) * np.sqrt(2.0))

    dmso = sk5_p[sk5_p["condition"] == "DMSO"].groupby(["peptide", "gene"], as_index=False).agg(pep0=("l2", "mean"), n0=("l2", "count"))
    meki = sk5_p[sk5_p["condition"] == "Binimetinib"].groupby(["peptide", "gene"], as_index=False).agg(pep1=("l2", "mean"), n1=("l2", "count"))
    m_sk5 = dmso.merge(meki, on=["peptide", "gene"], how="inner")
    m_sk5 = m_sk5[(m_sk5["n0"] >= 2) & (m_sk5["n1"] >= 2) & (m_sk5["gene"] != "") & (~m_sk5["gene"].str.contains(";"))].copy()
    m_sk5["dPep"] = m_sk5["pep1"] - m_sk5["pep0"]
    m_sk5["abund_base"] = m_sk5["pep0"]
    m_sk5["abund_overall"] = 0.5 * (m_sk5["pep0"] + m_sk5["pep1"])
    m_sk5 = m_sk5.merge(sk5_om[["gene", "prot_l2fc_100nM"]].dropna(), on="gene", how="inner")
    m_sk5["dProt"] = m_sk5["prot_l2fc_100nM"].astype(float)

    al_list, aff_list = [], []
    for p in m_sk5["peptide"].astype(str):
        if len(p) == 9 and ("SKMEL5", p) in mhc_lookup:
            al, _, aff = mhc_lookup[("SKMEL5", p)]
        elif p in sk5_non9_map:
            al, aff = sk5_non9_map[p]
        else:
            al, aff = "", np.nan
        al_list.append(al)
        aff_list.append(aff)
    m_sk5["hla_allele"] = al_list
    m_sk5["affinity_nM"] = aff_list
    m_sk5["hla_valid"] = m_sk5["hla_allele"].str.match(r"^HLA-[ABC]\*\d{2}:\d{2}$")
    m_sk5["is_binder_500"] = m_sk5["hla_valid"] & (m_sk5["affinity_nM"] <= 500.0)
    m_sk5["locus"] = np.where(m_sk5["hla_valid"], "HLA-" + m_sk5["hla_allele"].str.extract(r"^HLA-([ABC])")[0], "Unassigned")
    contrasts.append(("SKMEL5 MEKi", "MHCflurry_2.2.0_all_lengths", m_sk5, exp_noise_sk5))

    return contrasts


def run_task_a2(mhc_lookup: dict[tuple[str, str], tuple[str, str, float]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute within-exact-HLA R^2, fixed-effect partial R^2, >2x sibling splits, and top-50% intensity controls."""
    contrasts = load_8_fig1d_contrasts(mhc_lookup)
    summary_rows: list[dict] = []
    per_allele_rows: list[dict] = []

    for regime_name, use_500_filter in [
        ("Strict_HLA_Binder_500nM", True),
        ("All_Assigned_BestAllele", False),
    ]:
        for label, source_tag, df_full, noise_sd in contrasts:
            # Overall Fig 1D benchmark numbers (all surviving peptides)
            r2_all = _safe_r2(df_full["dProt"].values, df_full["dPep"].values)
            ng_all, fg_all, np_all, fp_all, med_all = _sibling_metrics_for_df(df_full, "gene")

            # Assigned subset for HLA-allele & locus controls
            sub = df_full[df_full["is_binder_500"]].copy() if use_500_filter else df_full[df_full["hla_valid"]].copy()
            r2_sub = _safe_r2(sub["dProt"].values, sub["dPep"].values)

            # 1(b) Locus-stratified R^2
            r2_loc = {}
            n_loc = {}
            for loc in ("HLA-A", "HLA-B", "HLA-C"):
                sl = sub[sub["locus"] == loc]
                n_loc[loc] = int(len(sl))
                r2_loc[loc] = _safe_r2(sl["dProt"].values, sl["dPep"].values, min_n=10)

            # 1(c) Weighted mean R^2 strictly within each exact 4-digit HLA allele
            w_num, w_den, n_al_used = 0.0, 0, 0
            for al, ga in sub.groupby("hla_allele"):
                r2_a = _safe_r2(ga["dProt"].values, ga["dPep"].values, min_n=10)
                if np.isfinite(r2_a):
                    w_num += len(ga) * r2_a
                    w_den += len(ga)
                    n_al_used += 1
                if regime_name == "Strict_HLA_Binder_500nM":
                    ng_a, fg_a, np_a, fp_a, med_a = _sibling_metrics_for_df(ga, "gene")
                    per_allele_rows.append(
                        {
                            "contrast": label,
                            "hla_allele": al,
                            "n_peptides": int(len(ga)),
                            "n_genes": int(ga["gene"].nunique()),
                            "r2_dPep_dProt": r2_a,
                            "n_multi_genes_within_allele": ng_a,
                            "frac_genes_gt2x_within_allele": fg_a,
                            "n_sibling_pairs_within_allele": np_a,
                            "frac_pairs_gt2x_within_allele": fp_a,
                            "median_abs_pair_diff_within_allele": med_a,
                        }
                    )
            r2_within_al_wmean = float(w_num / w_den) if w_den > 0 else np.nan

            # 1(d) Partial R^2 after removing exact HLA-allele fixed effects (FWL exact identity check)
            al_counts = sub["hla_allele"].value_counts()
            valid_als = set(al_counts[al_counts >= 2].index)
            sub_fe = sub[sub["hla_allele"].isin(valid_als)].copy()
            y_fe = sub_fe["dPep"].values
            x_fe = sub_fe["dProt"].values
            y_dm = y_fe - sub_fe.groupby("hla_allele")["dPep"].transform("mean").values
            x_dm = x_fe - sub_fe.groupby("hla_allele")["dProt"].transform("mean").values
            r2_partial_fe = _safe_r2(x_dm, y_dm, min_n=10)

            # Verify partial R^2 == (R^2_full - R^2_FE) / (1 - R^2_FE)
            ss_tot = float(np.sum((y_fe - y_fe.mean()) ** 2))
            ss_res_fe = float(np.sum(y_dm ** 2))
            r2_allele_fe_only = 1.0 - ss_res_fe / ss_tot if ss_tot > 0 else np.nan
            slope_dm = float((x_dm @ y_dm) / (x_dm @ x_dm)) if np.sum(x_dm ** 2) > 0 else 0.0
            ss_res_full = float(np.sum((y_dm - slope_dm * x_dm) ** 2))
            r2_full_fe_plus_prot = 1.0 - ss_res_full / ss_tot if ss_tot > 0 else np.nan
            if np.isfinite(r2_partial_fe) and r2_allele_fe_only < 1.0 - 1e-12:
                partial_check = (r2_full_fe_plus_prot - r2_allele_fe_only) / (1.0 - r2_allele_fe_only)
                assert abs(r2_partial_fe - partial_check) < 1e-10

            # 2(a) Overall on assigned subset & full
            ng_sub, fg_sub, np_sub, fp_sub, med_sub = _sibling_metrics_for_df(sub, "gene")

            # 2(b) Exact same 4-digit HLA allele siblings
            n_prot_sa, f_prot_sa, n_clust_sa, f_clust_sa, n_pairs_sa, f_pairs_sa, med_sa = _same_allele_protein_level(sub)

            # 2(c) Within-locus (A-A, B-B, C-C, pooled) vs Cross-locus (B vs A, any cross-locus)
            ng_aa, fg_aa, np_aa, fp_aa, _ = _sibling_metrics_for_df(sub[sub["locus"] == "HLA-A"], "gene")
            ng_bb, fg_bb, np_bb, fp_bb, _ = _sibling_metrics_for_df(sub[sub["locus"] == "HLA-B"], "gene")
            ng_cc, fg_cc, np_cc, fp_cc, _ = _sibling_metrics_for_df(sub[sub["locus"] == "HLA-C"], "gene")
            n_prot_wl, f_prot_wl, _, _, np_wl, fp_wl, _ = _same_allele_protein_level(
                sub.assign(hla_allele=sub["locus"])
            )
            ng_ba, np_ba, fg_max_ba, fg_mean_ba, fp_ba, mean_signed_ba = _cross_locus_ba_metrics(sub)
            ng_xany, np_xany, fg_xany, fp_xany = _cross_locus_any_metrics(sub)

            # 2(d) Top-50% high-abundance peptides only (baseline abundance, plus overall abundance sensitivity)
            med_b_all = float(df_full["abund_base"].median())
            top50_all = df_full[df_full["abund_base"] >= med_b_all].copy()
            r2_top50_all = _safe_r2(top50_all["dProt"].values, top50_all["dPep"].values)
            ng_top50_all, fg_top50_all, np_top50_all, fp_top50_all, _ = _sibling_metrics_for_df(top50_all, "gene")

            med_b_sub = float(sub["abund_base"].median()) if len(sub) else np.nan
            top50_sub = sub[sub["abund_base"] >= med_b_sub].copy() if len(sub) else sub
            r2_top50_sub = _safe_r2(top50_sub["dProt"].values, top50_sub["dPep"].values)
            n_prot_sa_top50, f_prot_sa_top50, _, _, np_sa_top50, fp_sa_top50, med_sa_top50 = _same_allele_protein_level(top50_sub)

            med_ov_sub = float(sub["abund_overall"].median()) if len(sub) else np.nan
            top50_ov_sub = sub[sub["abund_overall"] >= med_ov_sub].copy() if len(sub) else sub
            n_prot_sa_top50_ov, f_prot_sa_top50_ov, _, _, np_sa_top50_ov, fp_sa_top50_ov, _ = _same_allele_protein_level(top50_ov_sub)

            summary_rows.append(
                {
                    "allele_filter_regime": regime_name,
                    "contrast": label,
                    "allele_source": source_tag,
                    "n_peptides_all": int(len(df_full)),
                    "n_peptides_hla": int(len(sub)),
                    "n_A": n_loc["HLA-A"],
                    "n_B": n_loc["HLA-B"],
                    "n_C": n_loc["HLA-C"],
                    "expected_replicate_diff_sd": noise_sd,
                    # Part 1: R^2
                    "r2_overall_all": r2_all,
                    "r2_overall_hla": r2_sub,
                    "r2_HLA_A": r2_loc["HLA-A"],
                    "r2_HLA_B": r2_loc["HLA-B"],
                    "r2_HLA_C": r2_loc["HLA-C"],
                    "r2_within_allele_weighted_mean": r2_within_al_wmean,
                    "n_alleles_in_weighted_r2": n_al_used,
                    "r2_allele_fe_only": r2_allele_fe_only,
                    "r2_full_prot_plus_allele_fe": r2_full_fe_plus_prot,
                    "r2_partial_given_allele_fe": r2_partial_fe,
                    # Part 2a: Overall >2x
                    "n_multi_genes_all": ng_all,
                    "frac_genes_gt2x_all": fg_all,
                    "n_pairs_all": np_all,
                    "frac_pairs_gt2x_all": fp_all,
                    "n_multi_genes_hla": ng_sub,
                    "frac_genes_gt2x_hla": fg_sub,
                    "n_pairs_hla": np_sub,
                    "frac_pairs_gt2x_hla": fp_sub,
                    # Part 2b: Same exact 4-digit allele
                    "n_genes_same_allele": n_prot_sa,
                    "frac_genes_same_allele_gt2x": f_prot_sa,
                    "n_gene_allele_clusters": n_clust_sa,
                    "frac_gene_allele_clusters_gt2x": f_clust_sa,
                    "n_pairs_same_allele": n_pairs_sa,
                    "frac_pairs_same_allele_gt2x": f_pairs_sa,
                    "median_abs_diff_same_allele": med_sa,
                    # Part 2c: Within-locus vs cross-locus
                    "n_genes_AA": ng_aa,
                    "frac_genes_AA_gt2x": fg_aa,
                    "n_pairs_AA": np_aa,
                    "frac_pairs_AA_gt2x": fp_aa,
                    "n_genes_BB": ng_bb,
                    "frac_genes_BB_gt2x": fg_bb,
                    "n_pairs_BB": np_bb,
                    "frac_pairs_BB_gt2x": fp_bb,
                    "n_genes_CC": ng_cc,
                    "frac_genes_CC_gt2x": fg_cc,
                    "n_pairs_CC": np_cc,
                    "frac_pairs_CC_gt2x": fp_cc,
                    "n_genes_within_locus_any": n_prot_wl,
                    "frac_genes_within_locus_any_gt2x": f_prot_wl,
                    "n_pairs_within_locus_any": np_wl,
                    "frac_pairs_within_locus_any_gt2x": fp_wl,
                    "n_genes_cross_B_vs_A": ng_ba,
                    "n_pairs_cross_B_vs_A": np_ba,
                    "frac_genes_cross_B_vs_A_max_gt2x": fg_max_ba,
                    "frac_genes_cross_B_vs_A_mean_gt2x": fg_mean_ba,
                    "frac_pairs_cross_B_vs_A_gt2x": fp_ba,
                    "mean_gene_dPep_B_minus_A": mean_signed_ba,
                    "n_genes_cross_locus_any": ng_xany,
                    "n_pairs_cross_locus_any": np_xany,
                    "frac_genes_cross_locus_any_gt2x": fg_xany,
                    "frac_pairs_cross_locus_any_gt2x": fp_xany,
                    # Part 2d: Top-50% abundance control
                    "r2_top50_base_all": r2_top50_all,
                    "n_multi_genes_top50_base_all": ng_top50_all,
                    "frac_genes_gt2x_top50_base_all": fg_top50_all,
                    "frac_pairs_gt2x_top50_base_all": fp_top50_all,
                    "r2_top50_base_hla": r2_top50_sub,
                    "n_genes_same_allele_top50_base": n_prot_sa_top50,
                    "frac_genes_same_allele_top50_base_gt2x": f_prot_sa_top50,
                    "n_pairs_same_allele_top50_base": np_sa_top50,
                    "frac_pairs_same_allele_top50_base_gt2x": fp_sa_top50,
                    "median_abs_diff_same_allele_top50_base": med_sa_top50,
                    "n_genes_same_allele_top50_overall": n_prot_sa_top50_ov,
                    "frac_genes_same_allele_top50_overall_gt2x": f_prot_sa_top50_ov,
                    "n_pairs_same_allele_top50_overall": np_sa_top50_ov,
                    "frac_pairs_same_allele_top50_overall_gt2x": fp_sa_top50_ov,
                }
            )

    return pd.DataFrame(summary_rows), pd.DataFrame(per_allele_rows)


# =============================================================================
# Publication Figure (4-Panel Summary PNG)
# =============================================================================
def make_summary_figure(
    df_a1: pd.DataFrame,
    df_newey: pd.DataFrame,
    df_a2: pd.DataFrame,
    out_png: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
        }
    )

    C_BLUE = "#0072B2"
    C_VERM = "#D55E00"
    C_TEAL = "#009E73"
    C_GOLD = "#E69F00"
    C_SKY = "#56B4E9"
    C_GRAY = "#64748B"

    fig = plt.figure(figsize=(12.2, 9.0), dpi=300)
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.36, left=0.17, right=0.96, top=0.92, bottom=0.10)

    # Panel A: 35-contrast LOLO & strict LOSO across pooled vs 3x locus-stratified bulge
    ax_a = fig.add_subplot(gs[0, 0])
    sub35 = df_a1[(df_a1["benchmark_scope"] == "Full35_16Lineages") & (df_a1["sequence_coding"] == "Isobaric_IL_Harmonized")].set_index("model_key")
    items_a = [
        ("Pooled_Bulge_4c", "Pooled Bulge-4c"),
        ("Pooled_Bulge_AA", "Pooled Bulge-AA"),
        ("Locus3x_Bulge_4c_Unweighted_Gated20", "3x Bulge-4c Unwt"),
        ("Locus3x_Bulge_AA_Unweighted_Gated20", "3x Bulge-AA Unwt"),
        ("Locus3x_Bulge_4c_Weighted", "3x Bulge-4c Wtd"),
        ("Locus3x_Bulge_AA_Weighted", "3x Bulge-AA Wtd"),
        ("Locus3x_NonAnchor_Unweighted_Gated20", "3x NonAnc Unwt"),
        ("Locus3x_NonAnchor_Weighted", "3x NonAnc Wtd"),
        ("CondABC_plus_3xBulgeAA_Unweighted_Gated20", "CondABC+3xBulge"),
        ("Cond_ABC_2df_exp9", "Cond. A/B/C (2 df)"),
        ("Full_P1_P9", "Full (P1-P9)"),
    ]
    y_a = np.arange(len(items_a))
    h = 0.36
    lolo_v = [float(sub35.loc[k, "lolo_auroc"]) for k, _ in items_a]
    loso_v = [float(sub35.loc[k, "loso_strict_auroc"]) for k, _ in items_a]
    ax_a.barh(y_a + h / 2, lolo_v, height=h, color=C_BLUE, label="16-Lineage LOLO", alpha=0.9)
    ax_a.barh(y_a - h / 2, loso_v, height=h, color=C_VERM, label="Strict Study LOSO", alpha=0.9)
    ax_a.axvline(0.5, ls="--", lw=0.8, color=C_GRAY)
    for yi, lv, sv in zip(y_a, lolo_v, loso_v):
        ax_a.text(lv + 0.012, yi + h / 2, f"{lv:.2f}", va="center", fontsize=6.5, color=C_BLUE)
        ax_a.text(sv + 0.012, yi - h / 2, f"{sv:.2f}", va="center", fontsize=6.5, color=C_VERM)
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([lbl for _, lbl in items_a], fontsize=7.2)
    ax_a.set_xlim(0.25, 1.12)
    ax_a.set_xlabel("AUROC (35 paired contrasts)", fontsize=8.0)
    ax_a.set_title("A. Locus-stratified vs. pooled bulge (I=L, 35 contrasts)", fontsize=8.6, fontweight="bold", loc="left")
    ax_a.legend(frameon=False, loc="lower right", fontsize=6.8)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # Panel B: Single-locus unweighted bulge & Newey (n=34) comparison
    ax_b = fig.add_subplot(gs[0, 1])
    items_b_35 = [
        ("Within_HLA_A_Bulge_AA", "35c Within-A Bulge"),
        ("Within_HLA_B_Bulge_AA_Gated20", "35c Within-B Bulge"),
        ("Within_HLA_C_Bulge_AA", "35c Within-C Bulge"),
    ]
    sub_nw = df_newey[df_newey["sequence_coding"] == "Isobaric_IL_Harmonized"].set_index("model_key")
    items_b_nw = [
        ("Pooled_Bulge_4c", "Newey Pooled Bulge-4c"),
        ("Pooled_Bulge_AA", "Newey Pooled Bulge-AA"),
        ("Locus3x_Bulge_4c_Unweighted", "Newey 3x Bulge-4c Unwt"),
        ("Locus3x_Bulge_AA_Unweighted", "Newey 3x Bulge-AA Unwt"),
        ("Locus3x_Bulge_AA_Weighted", "Newey 3x Bulge-AA Wtd"),
        ("Cond_ABC_2df", "Newey Cond. A/B/C"),
    ]
    y_b = np.arange(len(items_b_35) + len(items_b_nw))
    vals_b1 = [float(sub35.loc[k, "lolo_auroc"]) for k, _ in items_b_35] + [
        float(sub_nw.loc[k, "cross_pdo_pooled_auroc"]) for k, _ in items_b_nw
    ]
    vals_b2 = [float(sub35.loc[k, "loso_strict_auroc"]) for k, _ in items_b_35] + [
        float(sub_nw.loc[k, "within_pdo_paired_concordance"]) for k, _ in items_b_nw
    ]
    labels_b = [l for _, l in items_b_35] + [l for _, l in items_b_nw]
    ax_b.barh(y_b + h / 2, vals_b1, height=h, color=C_SKY, label="LOLO / Cross-PDO AUROC", alpha=0.95)
    ax_b.barh(y_b - h / 2, vals_b2, height=h, color=C_TEAL, label="LOSO / Paired PDO Conc.", alpha=0.95)
    ax_b.axhline(len(items_b_35) - 0.5, ls=":", lw=0.8, color=C_GRAY)
    ax_b.axvline(0.5, ls="--", lw=0.8, color=C_GRAY)
    for yi, v1, v2 in zip(y_b, vals_b1, vals_b2):
        ax_b.text(v1 + 0.012, yi + h / 2, f"{v1:.2f}", va="center", fontsize=6.5, color="#0369A1")
        ax_b.text(v2 + 0.012, yi - h / 2, f"{v2:.2f}", va="center", fontsize=6.5, color="#047857")
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(labels_b, fontsize=7.0)
    ax_b.set_xlim(0.25, 1.15)
    ax_b.set_ylim(-0.6, len(y_b) + 0.9)
    ax_b.set_xlabel("AUROC / Paired concordance", fontsize=8.0)
    ax_b.set_title("B. Single-locus sensors & Newey PDOs (n=34)", fontsize=8.6, fontweight="bold", loc="left")
    ax_b.legend(frameon=False, loc="upper right", ncol=2, fontsize=6.5)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # Panel C: Task A2 Prot->Pep R^2 overall vs within-exact-allele & partial FE
    sub_a2 = df_a2[df_a2["allele_filter_regime"] == "Strict_HLA_Binder_500nM"].copy()
    x_c = np.arange(len(sub_a2))
    w_c = 0.25
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.bar(x_c - w_c, 100.0 * sub_a2["r2_overall_hla"], width=w_c, color=C_VERM, label="Overall (HLA-bound)")
    ax_c.bar(x_c, 100.0 * sub_a2["r2_within_allele_weighted_mean"], width=w_c, color=C_BLUE, label="Weighted within-allele")
    ax_c.bar(x_c + w_c, 100.0 * sub_a2["r2_partial_given_allele_fe"], width=w_c, color=C_TEAL, label="Partial (after allele FE)")
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(sub_a2["contrast"], fontsize=7.0, rotation=32, ha="right")
    ax_c.set_ylabel("Proteome $\\to$ Peptide $R^2$ (%)", fontsize=8.0)
    ax_c.set_ylim(0, max(25.0, float(100.0 * sub_a2[["r2_overall_hla", "r2_within_allele_weighted_mean", "r2_partial_given_allele_fe"]].max().max()) + 6.0))
    ax_c.set_title("C. Proteome $R^2$ remains low within 4-digit HLA", fontsize=8.6, fontweight="bold", loc="left")
    ax_c.legend(frameon=False, loc="upper right", fontsize=6.8)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    # Panel D: Task A2 >2x Sibling Splitting overall vs same-exact-allele vs top-50% abundance
    ax_d = fig.add_subplot(gs[1, 1])
    w_d = 0.25
    ax_d.bar(x_c - w_d, 100.0 * sub_a2["frac_genes_gt2x_all"], width=w_d, color=C_GRAY, label="Overall $>2\\times$ (% genes)")
    ax_d.bar(x_c, 100.0 * sub_a2["frac_genes_same_allele_gt2x"], width=w_d, color=C_BLUE, label="Same exact allele (% genes)")
    ax_d.bar(x_c + w_d, 100.0 * sub_a2["frac_genes_same_allele_top50_base_gt2x"], width=w_d, color=C_GOLD, label="Same allele, top-50% abund.")
    ax_d.set_xticks(x_c)
    ax_d.set_xticklabels(sub_a2["contrast"], fontsize=7.0, rotation=32, ha="right")
    ax_d.set_ylabel("Multi-peptide proteins $>2\\times$ (%)", fontsize=8.0)
    ax_d.set_ylim(0, 86.0)
    ax_d.set_title("D. $>2\\times$ splitting holds within allele & top-50%", fontsize=8.6, fontweight="bold", loc="left")
    ax_d.legend(frameon=False, loc="upper right", fontsize=6.8)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)

    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mhc_lookup = load_mhc_lookup()

    # Task A1
    df_a1, df_sparsity = run_task_a1_benchmark35(mhc_lookup)
    df_a1.to_csv(OUT_DIR / "task_a1_locus_bulge.tsv", sep="\t", index=False)
    df_sparsity.to_csv(OUT_DIR / "task_a1_locus_sparsity_counts.tsv", sep="\t", index=False)

    df_newey = run_task_a1_newey(mhc_lookup)
    df_newey.to_csv(OUT_DIR / "task_a1_newey_locus_bulge.tsv", sep="\t", index=False)

    # Task A2
    df_a2, df_a2_per_al = run_task_a2(mhc_lookup)
    df_a2.to_csv(OUT_DIR / "task_a2_sibling_hla_control.tsv", sep="\t", index=False)
    df_a2_per_al.to_csv(OUT_DIR / "task_a2_per_allele_r2_and_siblings.tsv", sep="\t", index=False)

    # Figure
    fig_path = OUT_DIR / "fig_exp_a_locus_bulge_and_sibling.png"
    make_summary_figure(df_a1, df_newey, df_a2, fig_path)

    # Compact summary JSON
    a1_il_35 = df_a1[(df_a1["benchmark_scope"] == "Full35_16Lineages") & (df_a1["sequence_coding"] == "Isobaric_IL_Harmonized")].set_index("model_key")
    a1_db_35 = df_a1[(df_a1["benchmark_scope"] == "Full35_16Lineages") & (df_a1["sequence_coding"] == "Database_20AA")].set_index("model_key")
    nw_il = df_newey[df_newey["sequence_coding"] == "Isobaric_IL_Harmonized"].set_index("model_key")
    a2_strict = df_a2[df_a2["allele_filter_regime"] == "Strict_HLA_Binder_500nM"]

    summary = {
        "task_a1_il_35": a1_il_35[["nominal_features", "lolo_auroc", "loso_strict_auroc", "skmel28_8run_auroc", "skmel28_drug4_wt_vs_dr_conc"]].round(4).to_dict("index"),
        "task_a1_db_35": a1_db_35[["nominal_features", "lolo_auroc", "loso_strict_auroc", "skmel28_8run_auroc", "skmel28_drug4_wt_vs_dr_conc"]].round(4).to_dict("index"),
        "task_a1_newey_il_n34": nw_il[["nominal_features", "cross_pdo_pooled_bal_acc", "cross_pdo_pooled_auroc", "within_pdo_paired_concordance"]].round(4).to_dict("index"),
        "task_a2_strict_500nM_summary": a2_strict[[
            "contrast", "n_peptides_all", "n_peptides_hla",
            "r2_overall_all", "r2_overall_hla", "r2_within_allele_weighted_mean", "r2_partial_given_allele_fe",
            "frac_genes_gt2x_all", "frac_genes_same_allele_gt2x", "frac_pairs_same_allele_gt2x",
            "frac_genes_same_allele_top50_base_gt2x", "frac_pairs_same_allele_top50_base_gt2x",
        ]].round(4).to_dict("records"),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Experiment A completed cleanly.")


if __name__ == "__main__":
    main()
