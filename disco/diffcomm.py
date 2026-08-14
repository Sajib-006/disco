"""
Component 5: Multi-sample differential communication analysis.

Mixed-effects model on patient-aggregated communication scores.
Patient-level permutation for null distribution — never spot-level.
"""
import numpy as np
import pandas as pd
from statsmodels.regression.mixed_linear_model import MixedLM
from scipy.stats import false_discovery_control


def aggregate_scores(
    comm_scores: dict,       # {edge_type: (N_edges,) tensor}
    cell_patient_ids: dict,  # {cell_type: (N_cells,) patient id array}
    edge_index_dict: dict,
) -> pd.DataFrame:
    """
    Aggregate per-edge communication scores to patient-level means.
    Returns DataFrame with columns: [patient, edge_type, mean_score, n_edges]
    """
    rows = []
    for edge_type, scores in comm_scores.items():
        s_type, _, r_type = edge_type
        edge_index = edge_index_dict[edge_type]
        s_patients = cell_patient_ids[s_type][edge_index[0].numpy()]

        for patient in np.unique(s_patients):
            mask = s_patients == patient
            rows.append({
                "patient": patient,
                "edge_type": str(edge_type),
                "mean_score": float(scores[mask].mean()),
                "n_edges": int(mask.sum()),
            })
    return pd.DataFrame(rows)


def differential_communication(
    scores_df: pd.DataFrame,          # output of aggregate_scores
    condition_map: dict,              # {patient_id: condition_label}
    n_permutations: int = 1000,
    fdr_alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Test for differential communication between two conditions using
    a linear mixed-effects model with patient random intercepts.

    Null distribution via patient-level label permutation.

    Returns DataFrame with columns:
        edge_type, beta, se, pval_permutation, qval_fdr, significant
    """
    scores_df = scores_df.copy()
    scores_df["condition"] = scores_df["patient"].map(condition_map)
    scores_df["condition_bin"] = (scores_df["condition"] == scores_df["condition"].unique()[0]).astype(float)
    scores_df["logit_score"] = np.log(
        scores_df["mean_score"].clip(1e-6, 1 - 1e-6) /
        (1 - scores_df["mean_score"].clip(1e-6, 1 - 1e-6))
    )

    results = []
    patients = scores_df["patient"].unique()

    for edge_type, grp in scores_df.groupby("edge_type"):
        if grp["condition_bin"].nunique() < 2:
            continue

        # fit mixed model: logit_score ~ condition + (1|patient)
        try:
            model = MixedLM(
                endog=grp["logit_score"],
                exog=grp[["condition_bin"]].assign(intercept=1.0)[["intercept", "condition_bin"]],
                groups=grp["patient"],
            )
            fit = model.fit(reml=True, disp=False)
            beta_obs = fit.params["condition_bin"]
        except Exception:
            continue

        # permutation null: permute condition labels at PATIENT level
        null_betas = []
        for _ in range(n_permutations):
            perm_map = dict(zip(patients, np.random.permutation(
                [condition_map[p] for p in patients]
            )))
            grp_perm = grp.copy()
            grp_perm["condition_bin"] = grp_perm["patient"].map(perm_map).map(
                {list(set(condition_map.values()))[0]: 1.0,
                 list(set(condition_map.values()))[1]: 0.0}
            )
            try:
                fit_p = MixedLM(
                    endog=grp_perm["logit_score"],
                    exog=grp_perm[["condition_bin"]].assign(intercept=1.0)[["intercept", "condition_bin"]],
                    groups=grp_perm["patient"],
                ).fit(reml=True, disp=False)
                null_betas.append(fit_p.params["condition_bin"])
            except Exception:
                null_betas.append(0.0)

        pval = np.mean(np.abs(null_betas) >= np.abs(beta_obs))
        results.append({"edge_type": edge_type, "beta": beta_obs, "pval": pval})

    results_df = pd.DataFrame(results)
    if len(results_df) > 0:
        results_df["qval"] = false_discovery_control(results_df["pval"], method="bh")
        results_df["significant"] = results_df["qval"] < fdr_alpha
    return results_df
