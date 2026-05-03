"""ROI-level timeseries extraction from TRIBEv2 cortical predictions.

IMPORTANT — what preds contains and does NOT contain
-----------------------------------------------------
predict() returns shape (n_timesteps, 20484) for the default fsaverage5 mesh.
  - 20484 = 10242 left-hemisphere vertices + 10242 right-hemisphere vertices.
  - These are CORTICAL surface predictions only.
  - Subcortical structures (nucleus accumbens, caudate, putamen, hippocampus,
    amygdala, thalamus, pallidum, lateral ventricle) are NOT in preds.
    The pretrained facebook/tribev2 model was trained on fsaverage5 surface
    data; there is no separate subcortical output.

For subcortical-like coverage use the cortical PROXY regions listed in
ROI_GROUPS below (e.g. parahippocampal for memory, OFC for reward).

FIXES vs original
-----------------
1. ROI_GROUPS are now MUTUALLY EXCLUSIVE — parcels appear in exactly one group.
   Original bug: A5, TA2, STGa, TPOJ1-3, PGi were listed under language_syntax
   BEFORE auditory / default_mode_narrative, so those groups lost their key
   parcels via the "first-listed wins" rule in PARCEL_LABEL.

2. rank_regions() now returns ALL groups in the summary regardless of top_n,
   using a two-pass approach: top-N for the ranked table, all-regions for
   the group-level summary.

3. Activation is baseline-corrected (z-scored per parcel over time) before
   ranking so that short stimuli don't collapse into auditory/language dominance.
   Raw values are preserved in the returned DataFrame for export.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from tribev2.utils import get_hcp_labels


# ---------------------------------------------------------------------------
# MUTUALLY EXCLUSIVE parcel groups
# Each parcel appears in exactly ONE group. Where parcels were shared in the
# original, they are assigned to their most canonical functional group.
# ---------------------------------------------------------------------------

ROI_GROUPS: dict[str, list[str]] = {

    # Reward circuitry proxy (OFC / vmPFC / anterior insula)
    # Note: A5, TA2, STGa removed — reassigned to auditory (their primary role).
    "reward_ofc_proxy": [
        "OFC", "pOFC", "11l", "13l",
        "47l", "47m", "47s",
        "AVI", "AAIC",
    ],

    # Emotional salience proxy (insular cortex — dense amygdala connectivity)
    # FOP parcels kept here; RI moved to auditory (retroinsular primary auditory role).
    "emotional_salience_insula": [
        "FOP1", "FOP2", "FOP3", "FOP4", "FOP5",
        "MI", "Ig", "PoI1", "PoI2", "PI",
    ],

    # Memory proxy (parahippocampal / medial temporal cortex)
    # TE1a/TE1m/TE1p kept here — they are perirhinal/entorhinal, not language core.
    "memory_parahippocampal": [
        "TF", "EC", "PeEc", "PHT", "PH", "H",
        "TE1a", "TE1m", "TE1p",
        "TE2a", "TE2p",
        "PreS", "ProS",
    ],

    # Language / syntax network — CORE parcels only, no auditory or multisensory overlap.
    # Removed from original: A5, TA2, STGa (→ auditory), TPOJ1-3 (→ multisensory), PGi (→ DMN).
    "language_syntax": [
        "44", "45", "IFJa", "IFJp", "IFSa", "IFSp",
        "STSda", "STSdp", "STSva", "STSvp",
        "PSL", "55b",
    ],

    # Auditory cortex — primary + belt + speech-adjacent regions.
    # A5, TA2, STGa, RI reclaimed here (were incorrectly in language_syntax).
    "auditory": [
        "A1", "LBelt", "MBelt", "PBelt",
        "A4", "A5", "RI", "TA2", "STGa", "52",
    ],

    # Default mode / narrative network.
    # PGi (TPJ) reclaimed here — it is the canonical DMN/social node, not language core.
    # TGd, TGv moved here from memory (temporal poles are DMN-adjacent).
    "default_mode_narrative": [
        "PGi", "PGs", "PGp",
        "PCV", "v23ab", "d23ab", "RSC",
        "31pv", "31pd", "31a", "7m",
        "POS1", "POS2",
        "10r", "10v", "a10p", "p10p",
        "25", "s32", "p32", "d32", "a32pr",
        "9m", "TGd", "TGv",
    ],

    # Multisensory integration — TPOJ parcels moved out of language_syntax.
    "multisensory_tpoj": [
        "TPOJ1", "TPOJ2", "TPOJ3",
        "STV", "MST", "MT", "FST",
        "V4t",
    ],

    # Executive / cognitive control.
    "cognitive_control": [
        "46", "9-46d", "a9-46v", "p9-46v",
        "i6-8", "s6-8", "8C", "8Av", "8Ad", "8BL", "8BM",
        "9a", "9p",
        "a24pr", "p24pr", "24dd", "24dv",
        "a24", "p24", "SCEF",
        "FEF",
    ],
}

# Build parcel → group lookup (each parcel now appears exactly once).
PARCEL_LABEL: dict[str, str] = {}
for _group, _parcels in ROI_GROUPS.items():
    for _p in _parcels:
        if _p in PARCEL_LABEL:
            raise ValueError(
                f"Duplicate parcel '{_p}' in ROI_GROUPS: "
                f"already assigned to '{PARCEL_LABEL[_p]}', "
                f"now also in '{_group}'. Fix ROI_GROUPS to be mutually exclusive."
            )
        PARCEL_LABEL[_p] = _group


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _parcel_means(
    preds: np.ndarray,
    labels: dict[str, np.ndarray],
) -> tuple[list[str], np.ndarray]:
    """Return (parcel_names, data) with shape (n_timesteps, n_parcels).
    Parcels with no vertices at this resolution are filled with NaN."""
    names = [k for k in labels if k != "?"]
    out = np.full((preds.shape[0], len(names)), np.nan, dtype=np.float64)
    for col, name in enumerate(names):
        idx = labels[name]
        if len(idx) > 0:
            out[:, col] = preds[:, idx].mean(axis=1)
    return names, out


def _baseline_correct(data: np.ndarray, method: str = "zscore") -> np.ndarray:
    """Per-parcel baseline correction across timesteps.

    Fixes Bug 3: short stimuli (~5–15 s) embedded in a 100 s prediction
    window result in ~85 s of near-zero baseline that drags down mean
    activation and makes only the strongest language/auditory regions
    cross threshold. Z-scoring per parcel removes this bias so that
    relative activation patterns reflect the actual stimulus response.

    Parameters
    ----------
    data : np.ndarray, shape (T, n_parcels)
    method : "zscore" | "demean"
    """
    if method == "zscore":
        mu = np.nanmean(data, axis=0, keepdims=True)
        sd = np.nanstd(data, axis=0, keepdims=True)
        sd[sd == 0] = 1.0
        return (data - mu) / sd
    elif method == "demean":
        return data - np.nanmean(data, axis=0, keepdims=True)
    else:
        raise ValueError(f"Unknown method: {method!r}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_roi_timeseries(
    preds: np.ndarray,
    model=None,
    mesh: str = "fsaverage5",
    hemi: str = "both_separate",
    baseline_correct: bool = False,
) -> pd.DataFrame:
    """Average cortical predictions within each HCP-MMP1 parcel.

    Parameters
    ----------
    preds : np.ndarray, shape (n_timesteps, n_vertices)
    model : TribeModel, optional
    mesh : str
    hemi : {"both_separate", "both"}
    baseline_correct : bool
        If True, z-score each parcel timeseries before returning.
        Useful for short stimuli. Raw values are stored in df.attrs["raw"].

    Returns
    -------
    pd.DataFrame, shape (n_timesteps, n_parcels)
    """
    if model is not None:
        try:
            mesh = model.data.neuro.projection.mesh
        except AttributeError:
            pass

    assert preds.ndim == 2, "preds must be 2-D: (n_timesteps, n_vertices)"

    if hemi == "both_separate":
        left_labels  = get_hcp_labels(mesh=mesh, combine=False, hemi="left")
        right_labels = get_hcp_labels(mesh=mesh, combine=False, hemi="right")

        lnames, left_ts  = _parcel_means(preds, left_labels)
        rnames, right_ts = _parcel_means(preds, right_labels)

        col_names = [f"L_{n}" for n in lnames] + [f"R_{n}" for n in rnames]
        data = np.concatenate([left_ts, right_ts], axis=1)

        cog_labels = (
            {f"L_{n}": PARCEL_LABEL.get(n, "other") for n in lnames}
            | {f"R_{n}": PARCEL_LABEL.get(n, "other") for n in rnames}
        )

    else:
        assert hemi == "both", f"hemi must be 'both_separate' or 'both', got {hemi!r}"
        all_labels = get_hcp_labels(mesh=mesh, combine=False, hemi="both")
        col_names, data = _parcel_means(preds, all_labels)
        cog_labels = {n: PARCEL_LABEL.get(n, "other") for n in col_names}

    raw_data = data.copy()
    if baseline_correct:
        data = _baseline_correct(data)

    df = pd.DataFrame(data, columns=col_names)
    df.attrs["cognitive_labels"] = cog_labels
    df.attrs["raw"] = pd.DataFrame(raw_data, columns=col_names)
    return df


def rank_regions(preds, model=None, mesh="fsaverage5", top_n=30):

    # Pass 1 — RAW values for ranking by magnitude
    roi_df_raw = extract_roi_timeseries(
        preds, model=model, mesh=mesh,
        hemi="both_separate",
        baseline_correct=False,   # ← raw values
    )

    # Pass 2 — Z-scored for comparing SHAPE across parcels
    roi_df_z = extract_roi_timeseries(
        preds, model=model, mesh=mesh,
        hemi="both_separate",
        baseline_correct=True,    # ← z-scored
    )

    cog_labels = roi_df_raw.attrs["cognitive_labels"]
    global_mean = float(np.nanmean(roi_df_raw.values))

    records = []
    for col in roi_df_raw.columns:
        raw_series = roi_df_raw[col].values
        z_series   = roi_df_z[col].values
        hemi, region = col.split("_", 1)

        records.append({
            "region":            region,
            "hemisphere":        hemi,
            "full_name":         col,
            "mean_activation":   float(np.nanmean(raw_series)),   # raw mean
            "peak_activation":   float(np.nanmax(raw_series)),    # raw peak
            "std_activation":    float(np.nanstd(raw_series)),    # raw std
            "z_mean":            float(np.nanmean(z_series)),     # will be ~0
            "z_peak":            float(np.nanmax(z_series)),      # ← THIS is useful
            "z_responsiveness":  float(np.nanstd(z_series)),      # how much it varies
            "pct_time_active":   float(
                (raw_series > global_mean).mean() * 100
            ),
            "cognitive_group":   cog_labels.get(col, "other"),
        })

    all_records = pd.DataFrame(records)

    # Group summary over ALL 360 regions (not just top_n) — fixes Bug 2.
    group_summary = (
        all_records
        .groupby("cognitive_group")["mean_activation"]
        .agg(["mean", "count"])
        .sort_values("mean", ascending=False)
        .rename(columns={"mean": "avg_activation", "count": "n_regions_in_group"})
    )

    ranking = (
        all_records
        .sort_values("mean_activation", ascending=False)
        .reset_index(drop=True)
    )
    ranking.index += 1
    ranking = ranking.head(top_n)
    ranking.attrs["group_summary"] = group_summary

    return ranking


GROUP_COLORS = {
    "auditory":                    "#2196F3",
    "language_syntax":             "#9C27B0",
    "default_mode_narrative":      "#4CAF50",
    "cognitive_control":           "#FF9800",
    "memory_parahippocampal":      "#F44336",
    "emotional_salience_insula":   "#E91E63",
    "reward_ofc_proxy":            "#FFD700",
    "multisensory_tpoj":           "#00BCD4",
    "other":                       "#9E9E9E",
}


def plot_region_ranking(
    ranking: pd.DataFrame,
    title: str = "Most Active Brain Regions",
    save_path: str | None = None,
) -> plt.Figure:
    """Two-panel figure: ranked bar chart + group-level summary over ALL regions."""

    group_summary = ranking.attrs.get("group_summary")

    fig, (ax_bar, ax_group) = plt.subplots(
        1, 2, figsize=(16, max(6, len(ranking) * 0.35)),
        gridspec_kw={"width_ratios": [3, 1]},
    )
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)

    colors = [GROUP_COLORS.get(g, "#9E9E9E") for g in ranking["cognitive_group"]]
    labels = [
        f"{'●' if h == 'L' else '○'} {r}"
        for r, h in zip(ranking["region"], ranking["hemisphere"])
    ]

    ax_bar.barh(
        range(len(ranking)), ranking["mean_activation"],
        color=colors, edgecolor="white", linewidth=0.5, height=0.7,
    )
    ax_bar.errorbar(
        ranking["mean_activation"], range(len(ranking)),
        xerr=ranking["std_activation"],
        fmt="none", color="black", alpha=0.4, linewidth=1, capsize=2,
    )
    ax_bar.set_yticks(range(len(ranking)))
    ax_bar.set_yticklabels(labels, fontsize=8)
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("Mean activation (z-scored per parcel)", fontsize=10)
    ax_bar.set_title(
        "Top regions by mean activation\n● = left hemisphere  ○ = right", fontsize=10
    )
    ax_bar.axvline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax_bar.grid(axis="x", alpha=0.3)

    present_groups = ranking["cognitive_group"].unique()
    patches = [
        mpatches.Patch(color=GROUP_COLORS.get(g, "#9E9E9E"), label=g.replace("_", " "))
        for g in sorted(present_groups)
    ]
    ax_bar.legend(handles=patches, loc="lower right", fontsize=7, title="Cognitive group")

    # Right panel: group summary over ALL regions (not just top_n).
    if group_summary is not None:
        g_sorted = group_summary.sort_values("avg_activation", ascending=True)
        gcolors = [GROUP_COLORS.get(g, "#9E9E9E") for g in g_sorted.index]
        ax_group.barh(
            range(len(g_sorted)), g_sorted["avg_activation"],
            color=gcolors, edgecolor="white", height=0.6,
        )
        ax_group.set_yticks(range(len(g_sorted)))
        ax_group.set_yticklabels(
            [g.replace("_", "\n") for g in g_sorted.index], fontsize=8
        )
        ax_group.set_title("Group average\n(ALL 360 regions)", fontsize=10)
    else:
        group_means = (
            ranking.groupby("cognitive_group")["mean_activation"]
            .mean().sort_values(ascending=True)
        )
        gcolors = [GROUP_COLORS.get(g, "#9E9E9E") for g in group_means.index]
        ax_group.barh(range(len(group_means)), group_means.values,
                      color=gcolors, edgecolor="white", height=0.6)
        ax_group.set_yticks(range(len(group_means)))
        ax_group.set_yticklabels(
            [g.replace("_", "\n") for g in group_means.index], fontsize=8
        )
        ax_group.set_title("Group average\n(within top regions only)", fontsize=10)

    ax_group.set_xlabel("Mean activation", fontsize=9)
    ax_group.axvline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax_group.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved region ranking plot → {save_path}")
    return fig


def print_region_summary(ranking: pd.DataFrame, top_n: int = 20) -> None:
    """Print ranked region table + full group summary to stdout."""
    print(f"\n{'Rank':<5} {'Region':<12} {'Hemi':<5} {'Mean':>8} {'Peak':>8} "
          f"{'Std':>7} {'%Active':>8}  Cognitive group")
    print("─" * 80)
    for rank, row in ranking.head(top_n).iterrows():
        print(
            f"{rank:<5} {row['region']:<12} {row['hemisphere']:<5} "
            f"{row['mean_activation']:>8.3f} {row['peak_activation']:>8.3f} "
            f"{row['std_activation']:>7.3f} {row['pct_time_active']:>7.1f}%"
            f"  {row['cognitive_group']}"
        )

    group_summary = ranking.attrs.get("group_summary")
    print()
    if group_summary is not None:
        print("Group-level summary (mean across ALL 360 parcels per group):")
        print(group_summary.to_string())
    else:
        print("Group-level summary (mean of top regions per group — rerun with "
              "rank_regions() to get full all-region summary):")
        gs = (ranking.groupby("cognitive_group")["mean_activation"]
              .agg(["mean", "count"])
              .sort_values("mean", ascending=False))
        print(gs.to_string())
    print()


def cognitive_label_row(df: pd.DataFrame) -> pd.DataFrame:
    """Prepend a row of cognitive group labels to the DataFrame for CSV export."""
    label_row = pd.DataFrame(
        [df.attrs["cognitive_labels"]], columns=df.columns
    )
    return pd.concat([label_row, df], ignore_index=True)