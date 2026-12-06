"""Refresh numerical fields in the deposited notebook summaries after assay regeneration."""

import json
from pathlib import Path

import pandas as pd

RELEASE = Path(__file__).resolve().parents[1]
RESULTS = RELEASE / "results"
DERIVED = RESULTS / "derived"


def read(pattern):
    (path,) = RESULTS.glob(pattern)
    return pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",")


def update(name, changes, remove=()):
    (path,) = DERIVED.glob(name)
    doc = json.loads(path.read_text())
    for key in remove:
        doc.pop(key, None)
    doc.update(changes)
    path.write_text(json.dumps(doc, indent=2) + "\n")


def main():
    source = json.loads(
        (RESULTS / "exp6_referee_falsifications/summary.json").read_text()
    )
    alias = {key.split("_", 1)[1]: val for key, val in source.items()}
    (RESULTS / "falsification_controls/summary.json").write_text(
        json.dumps(alias, indent=2) + "\n"
    )

    counts = read("remediation/assay_arm_counts.csv").query("study=='Newey2019'")
    years = counts.groupby("condition")["dates_or_years"].first()
    update(
        "step01_qc_rules.json",
        {
            "newey_untreated_era": int(years["UT"]),
            "newey_treated_era": int(years["IFNg"]),
        },
        ("newey_primary_era",),
    )
    inventory = read("derived/step01_cohort_inventory.tsv")
    inventory.loc[
        inventory.Cohort_Table.str.startswith("Carre 2025"), "Samples_or_Arms"
    ] = 2
    inventory.to_csv(DERIVED / "step01_cohort_inventory.tsv", sep="\t", index=False)

    elasticity = pd.concat(
        [
            read("exp1*/perturbation_elasticity_summary.tsv").r_squared,
            read("exp7*/exp7a_followup_elasticity_and_ub.tsv").r_squared,
        ]
    )
    assert len(elasticity) == 8
    update(
        "step02*.json",
        {
            "all_eight_proteome_r2_min": elasticity.min(),
            "all_eight_proteome_r2_max": elasticity.max(),
        },
    )
    cross = read("exp7*/exp7c_cross_lineage_study_transfer.tsv").set_index(
        "representation"
    )
    il = read("exp7*/exp7c_isobaric_il_sensitivity.tsv").set_index("representation")
    ko = (
        read("exp8*/kitagawa_oaxaca_locus_vs_motif_decomposition.csv")
        .query(
            "regime == 'MHCflurry35_Hard_500nM' and sequence_coding == 'Isobaric_IL_Harmonized' and eval_split == 'LOSO'"
        )
        .iloc[0]
    )
    update(
        "step03*.json",
        {
            "pos180_lolo_auroc": cross.loc["R2_PosAA180", "lolo_auroc"],
            "pos180_il_loso_auroc": il.loc[
                "R2_PosAA180_IL", "loso_strict_disjoint_lineage_auroc"
            ],
            "kitagawa_loso_within_pct": ko.pct_linear_gap_from_within_locus,
            "kitagawa_loso_between_pct": ko.pct_linear_gap_from_between_locus,
        },
    )
    censor = (
        read("exp3*/censoring_bounds_all_programs.tsv")
        .query("background=='UWB1.289' and program=='E2F_TARGETS'")
        .iloc[0]
    )
    ablation = (
        read("remediation/top_gene_metrics.csv")
        .query("tuning=='corrected' and ranking=='class difference'")
        .iloc[0]
    )
    update(
        "step04*.json",
        {
            "ablation_10pct_pos180_lolo": ablation.LOLO,
            "uwb1289_e2f_theta_per_run_min": censor.theta_per_run_min,
        },
    )
    verification = json.loads((RESULTS / "verification_audit.json").read_text())
    figures = sorted((RELEASE / "figures").glob("*.pdf"))
    tables = sorted((RESULTS / "tables").glob("*.csv"))
    assert len(figures) == 14 and all(
        p.read_bytes().startswith(b"%PDF") for p in figures
    )
    assert (
        tables
        and all(not pd.read_csv(p).empty for p in tables)
        and verification["all_passed"]
    )
    update(
        "step05*.json",
        {
            "n_figures_verified": len(figures),
            "n_csv_tables_verified": len(tables),
            "audit_passed": verification["n_passed"],
            "audit_total": verification["n_checks"],
        },
    )


if __name__ == "__main__":
    main()
