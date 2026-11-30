"""
Official SHAP (`https://github.com/shap/shap`) Explainability Module for `SeismicMultiModalFusion`
==================================================================================================
Computes strictly on held-out out-of-sample test folds using `shap.GradientExplainer` and
`shap.Explanation` / `shap.plots`:
  1. Modality gate-weight attributions stratified across peak horizon magnitude regimes
     (`Mw < 4.5`, `4.5 <= Mw < 5.0`, `Mw >= 5.0`).
  2. Multi-branch SHAP GradientExplainer expected-gradient attributions (`shap.GradientExplainer`)
     calibrated against chronologically prior training backgrounds (zero test-set background leakage)
     for both:
       - Probabilistic Exceedance Detection (`Mw >= 5.0` calibrated logit)
       - Expected Peak Magnitude Regression (`Mw` physical units)
  3. Publication-quality SHAP visualizations via official `shap.plots` (`beeswarm`, `bar`,
     `waterfall`, `scatter`) plus Branch A temporal SHAP heatmaps, BiGRU Attention vs SHAP
     diagnostics, and stratified modality gate attribution charts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
import torch
import torch.nn as nn
import torch.nn.functional as F

from seismic_fusion.config import (
    BRANCH_A_FEATURE_NAMES,
    BRANCH_B_FEATURE_NAMES,
    BRANCH_C_FEATURE_NAMES,
)
from seismic_fusion.model import DeepSeismicEnsemble

GROUPED_FEATURE_NAMES: tuple[str, ...] = (
    tuple(f"[A] {n}" for n in BRANCH_A_FEATURE_NAMES)
    + tuple(f"[B] {n}" for n in BRANCH_B_FEATURE_NAMES)
    + ("[B] focal_station_routing",)
    + tuple(f"[C] {n}" for n in BRANCH_C_FEATURE_NAMES)
)


class _PackedEnsembleSHAPWrapper(nn.Module):
    """
    Differentiable single-tensor wrapper over all frozen `DeepSeismicEnsemble` members for
    `shap.GradientExplainer`. Packing `(wf, node_feats, station_onehot, phys_feats)` into a
    single continuous `(B, D_total)` tensor preserves the exact shared-alpha path integral while
    computing gradients for all 3 branches in a single backward pass per draw batch.
    """

    def __init__(
        self,
        ensemble: DeepSeismicEnsemble,
        adj_norm: np.ndarray,
        wf_shape: tuple[int, int],
        nf_shape: tuple[int, int],
        n_stations: int,
        phys_dim: int,
        task: str = "detection",
        target_col: int = 2,
    ) -> None:
        super().__init__()
        self.members = nn.ModuleList(ensemble.members)
        for m in self.members:
            m.eval()
            m.requires_grad_(False)
        self.register_buffer("adj_t", torch.from_numpy(adj_norm.astype(np.float32)))
        self.wf_c, self.wf_l = wf_shape
        self.nf_v, self.nf_f = nf_shape
        self.n_stations = n_stations
        self.phys_dim = phys_dim
        self.s1 = self.wf_c * self.wf_l
        self.s2 = self.s1 + self.nf_v * self.nf_f
        self.s3 = self.s2 + self.n_stations
        self.task = task
        self.target_col = target_col
        self.mag_center = float(ensemble.mag_center)
        self.mag_scale = float(ensemble.mag_scale)

    def forward(self, z_flat: torch.Tensor) -> torch.Tensor:
        bsz = z_flat.size(0)
        wf = z_flat[:, : self.s1].reshape(bsz, self.wf_c, self.wf_l)
        nf = z_flat[:, self.s1 : self.s2].reshape(bsz, self.nf_v, self.nf_f)
        st_oh = z_flat[:, self.s2 : self.s3]
        pf = z_flat[:, self.s3 :]
        mm = torch.ones((bsz, 3), dtype=z_flat.dtype, device=z_flat.device)

        preds = []
        for model in self.members:
            out = model(wf, nf, self.adj_t, st_oh, pf, mm)
            if self.task == "detection":
                col = min(self.target_col, out["det_logits"].size(1) - 1)
                preds.append(out["det_logits"][:, col : col + 1])
            else:
                mu_phys = out["mu_mag"].unsqueeze(-1) * self.mag_scale + self.mag_center
                preds.append(mu_phys)
        return torch.mean(torch.stack(preds, dim=0), dim=0)


def _pack_shap_tensor(
    tensors: dict[str, np.ndarray],
    indices: np.ndarray,
    n_stations: int,
    device: torch.device,
) -> torch.Tensor:
    n = len(indices)
    wf = torch.from_numpy(tensors["kinematic_seq"][indices].astype(np.float32)).reshape(n, -1)
    nf = torch.from_numpy(tensors["node_feats"][indices].astype(np.float32)).reshape(n, -1)
    si_int = torch.from_numpy(tensors["station_idx"][indices].astype(np.int64))
    st_oh = F.one_hot(si_int, num_classes=n_stations).to(torch.float32)
    pf = torch.from_numpy(tensors["phys_feats"][indices].astype(np.float32)).reshape(n, -1)
    return torch.cat([wf, nf, st_oh, pf], dim=1).to(device)


def _unpack_shap_array(
    flat_shap: np.ndarray,
    wf_shape: tuple[int, int],
    nf_shape: tuple[int, int],
    n_stations: int,
    phys_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z = np.asarray(flat_shap, dtype=np.float64)
    if z.ndim == 3 and z.shape[-1] == 1:
        z = z[..., 0]
    n = z.shape[0]
    s1 = wf_shape[0] * wf_shape[1]
    s2 = s1 + nf_shape[0] * nf_shape[1]
    s3 = s2 + n_stations
    phi_wf = z[:, :s1].reshape(n, wf_shape[0], wf_shape[1])
    phi_nf = z[:, s1:s2].reshape(n, nf_shape[0], nf_shape[1])
    phi_st = z[:, s2:s3]
    phi_pf = z[:, s3 : s3 + phys_dim]
    return phi_wf, phi_nf, phi_st, phi_pf


def _build_grouped_feature_matrix(
    tensors: dict[str, np.ndarray],
    indices: np.ndarray,
) -> np.ndarray:
    """Representative scalar feature values `(N, 28)` for `shap.Explanation.data` coloring."""
    wf_sub = tensors["kinematic_seq"][indices]        # (N, 6, 16) -> most recent causal step [-1]
    nf_sub = tensors["node_feats"][indices]           # (N, V, 9)
    si_sub = tensors["station_idx"][indices]          # (N,)
    pf_sub = tensors["phys_feats"][indices]           # (N, 12)

    wf_val = wf_sub[:, :, -1]                         # (N, 6)
    nf_val = nf_sub[np.arange(len(indices)), si_sub]  # (N, 9) focal station features
    st_val = si_sub[:, None].astype(np.float32)       # (N, 1)
    return np.concatenate([wf_val, nf_val, st_val, pf_sub], axis=1).astype(np.float32)


def compute_stratified_gate_attributions(
    ensemble: DeepSeismicEnsemble,
    heldout_tensors: dict[str, np.ndarray],
    adj_norm: np.ndarray,
    primary_col: int = 2,
) -> dict[str, Any]:
    """Stratifies learned modality gate weights by observed forward-horizon peak Mw regime."""
    pred = ensemble.predict(heldout_tensors, adj_norm, primary_col=primary_col)
    gates = pred["gate_weights"]  # (N, 3)
    mw = heldout_tensors["future_max_mw"]
    reg = heldout_tensors["reg_mask"]

    strata = {
        "all_heldout": np.ones(len(mw), dtype=bool),
        "Mw_lt_4.5": reg & (mw < 4.5),
        "4.5_le_Mw_lt_5.0": reg & (mw >= 4.5) & (mw < 5.0),
        "Mw_ge_5.0": reg & (mw >= 5.0),
    }
    branch_labels = ("branch_a_kinematic_seq", "branch_b_geodesic_gnn", "branch_c_catalog_etas")
    out: dict[str, Any] = {}
    for s_name, mask in strata.items():
        cnt = int(np.sum(mask))
        if cnt == 0:
            out[s_name] = {"count": 0, "status": "empty_stratum"}
            continue
        sub = gates[mask]
        out[s_name] = {
            "count": cnt,
            "mean": {b: round(float(np.mean(sub[:, i])), 5) for i, b in enumerate(branch_labels)},
            "std": {b: round(float(np.std(sub[:, i])), 5) for i, b in enumerate(branch_labels)},
            "median": {b: round(float(np.median(sub[:, i])), 5) for i, b in enumerate(branch_labels)},
        }
    return out


def compute_shap_attributions_heldout(
    ensemble: DeepSeismicEnsemble,
    heldout_tensors: dict[str, np.ndarray],
    adj_norm: np.ndarray,
    background_tensors: dict[str, np.ndarray] | None = None,
    target_col: int = 2,
    nsamples: int = 128,
    n_background: int = 48,
    max_eval_records: int = 64,
    random_seed: int = 20261130,
    include_raw_explanations: bool = False,
) -> dict[str, Any]:
    """
    Computes multi-branch SHAP attributions on held-out test records using official
    `shap.GradientExplainer` (`https://github.com/shap/shap`) against chronologically
    strictly-prior training background records.
    """
    if not ensemble.members:
        raise RuntimeError("Ensemble must be fitted before computing SHAP attributions.")

    n_total = len(heldout_tensors["y_exceed"])
    if n_total > max_eval_records:
        sel = np.linspace(0, n_total - 1, max_eval_records, dtype=np.int64)
    else:
        sel = np.arange(n_total, dtype=np.int64)

    n_stations = int(adj_norm.shape[0])
    wf_shape = (
        int(heldout_tensors["kinematic_seq"].shape[1]),
        int(heldout_tensors["kinematic_seq"].shape[2]),
    )
    nf_shape = (
        int(heldout_tensors["node_feats"].shape[1]),
        int(heldout_tensors["node_feats"].shape[2]),
    )
    phys_dim = int(heldout_tensors["phys_feats"].shape[1])
    device = ensemble.device

    bg_source = background_tensors if background_tensors is not None else getattr(ensemble, "train_background_", None)
    if bg_source is not None and len(bg_source["kinematic_seq"]) > 0:
        n_bg_avail = len(bg_source["kinematic_seq"])
        bg_idx = (
            np.linspace(0, n_bg_avail - 1, n_background, dtype=np.int64)
            if n_bg_avail > n_background
            else np.arange(n_bg_avail, dtype=np.int64)
        )
        bg_flat = _pack_shap_tensor(bg_source, bg_idx, n_stations, device)
        bg_provenance = f"chronological_inner_train_background (n={len(bg_idx)})"
    else:
        n_ref = min(16, len(sel))
        s1 = wf_shape[0] * wf_shape[1]
        s2 = s1 + nf_shape[0] * nf_shape[1]
        bg_flat = torch.zeros((n_ref, s2 + n_stations + phys_dim), dtype=torch.float32, device=device)
        bg_flat[:, s2 : s2 + n_stations] = 1.0 / float(n_stations)
        bg_provenance = f"zero_standardized_reference_baseline (n={n_ref})"

    eval_flat = _pack_shap_tensor(heldout_tensors, sel, n_stations, device)
    grouped_data = _build_grouped_feature_matrix(heldout_tensors, sel)

    # Disable cuDNN only when running on CUDA (avoids RNN eval-mode backward error without slowing CPU MKL-DNN)
    prev_cudnn = torch.backends.cudnn.enabled
    if device.type == "cuda":
        torch.backends.cudnn.enabled = False

    try:
        batch_sz = max(64, nsamples)
        # 1. Detection SHAP (`Mw >= threshold` logit)
        det_wrapper = _PackedEnsembleSHAPWrapper(
            ensemble, adj_norm, wf_shape, nf_shape, n_stations, phys_dim, task="detection", target_col=target_col
        ).to(device).eval()
        det_explainer = shap.GradientExplainer(det_wrapper, bg_flat, batch_size=batch_sz, local_smoothing=0)
        det_raw = det_explainer.shap_values(eval_flat, nsamples=nsamples, rseed=random_seed)
        det_wf, det_nf, det_st, det_pf = _unpack_shap_array(
            det_raw[0] if isinstance(det_raw, list) else det_raw, wf_shape, nf_shape, n_stations, phys_dim
        )

        with torch.no_grad():
            det_base = float(det_wrapper(bg_flat).mean().item())
            det_pred = det_wrapper(eval_flat).cpu().numpy().ravel()

            # Extract Branch A learned BiGRU temporal attention weights for Attention-vs-SHAP diagnostic
            att_list = []
            wf_eval = torch.from_numpy(heldout_tensors["kinematic_seq"][sel].astype(np.float32)).to(device)
            nf_eval = torch.from_numpy(heldout_tensors["node_feats"][sel].astype(np.float32)).to(device)
            si_eval = torch.from_numpy(heldout_tensors["station_idx"][sel].astype(np.int64)).to(device)
            pf_eval = torch.from_numpy(heldout_tensors["phys_feats"][sel].astype(np.float32)).to(device)
            mm_eval = torch.ones((len(sel), 3), dtype=torch.float32, device=device)
            adj_t = torch.from_numpy(adj_norm.astype(np.float32)).to(device)
            for m in ensemble.members:
                att_list.append(
                    m(wf_eval, nf_eval, adj_t, si_eval, pf_eval, mm_eval)["temporal_attention"].cpu().numpy()
                )
            mean_temporal_attention = np.mean(np.stack(att_list, axis=0), axis=0)  # (N_eval, 16)

        # 2. Magnitude SHAP (`Peak Mw` physical units on eligible earthquakes)
        reg_sub = heldout_tensors["reg_mask"][sel]
        mag_local_idx = np.flatnonzero(reg_sub)
        if len(mag_local_idx) == 0:
            mag_local_idx = np.arange(len(sel))
        mag_flat = eval_flat[mag_local_idx]
        mag_wrapper = _PackedEnsembleSHAPWrapper(
            ensemble, adj_norm, wf_shape, nf_shape, n_stations, phys_dim, task="magnitude", target_col=target_col
        ).to(device).eval()
        mag_explainer = shap.GradientExplainer(mag_wrapper, bg_flat, batch_size=batch_sz, local_smoothing=0)
        mag_raw = mag_explainer.shap_values(mag_flat, nsamples=nsamples, rseed=random_seed + 1)
        mag_wf, mag_nf, mag_st, mag_pf = _unpack_shap_array(
            mag_raw[0] if isinstance(mag_raw, list) else mag_raw, wf_shape, nf_shape, n_stations, phys_dim
        )

        with torch.no_grad():
            mag_base = float(mag_wrapper(bg_flat).mean().item())
            mag_pred = mag_wrapper(mag_flat).cpu().numpy().ravel()
    finally:
        if device.type == "cuda":
            torch.backends.cudnn.enabled = prev_cudnn

    # Group tensor SHAP values into 28 named multi-modal features preserving exact sum
    det_grouped = np.concatenate(
        [
            det_wf.sum(axis=2),               # (N, 6) Branch A channels
            det_nf.sum(axis=1),               # (N, 9) Branch B node features
            det_st.sum(axis=1, keepdims=True),  # (N, 1) Branch B focal station routing
            det_pf,                           # (N, 12) Branch C physics features
        ],
        axis=1,
    )
    det_residual = det_pred - det_base - det_grouped.sum(axis=1)

    mag_grouped = np.concatenate(
        [
            mag_wf.sum(axis=2),
            mag_nf.sum(axis=1),
            mag_st.sum(axis=1, keepdims=True),
            mag_pf,
        ],
        axis=1,
    )
    mag_residual = mag_pred - mag_base - mag_grouped.sum(axis=1)

    wf_imp = np.mean(np.abs(det_wf).sum(axis=2), axis=0)   # (6,)
    nf_imp = np.mean(np.abs(det_nf).sum(axis=1), axis=0)   # (9,)
    pf_imp = np.mean(np.abs(det_pf), axis=0)               # (12,)

    mag_wf_imp = np.mean(np.abs(mag_wf).sum(axis=2), axis=0)
    mag_nf_imp = np.mean(np.abs(mag_nf).sum(axis=1), axis=0)
    mag_pf_imp = np.mean(np.abs(mag_pf), axis=0)

    def ranked_dict(names: tuple[str, ...], vals: np.ndarray) -> dict[str, float]:
        pairs = sorted(zip(names, vals.tolist()), key=lambda kv: kv[1], reverse=True)
        return {k: round(float(v), 6) for k, v in pairs}

    out: dict[str, Any] = {
        "shap_version": shap.__version__,
        "explainer": "shap.GradientExplainer",
        "background_provenance": bg_provenance,
        "evaluated_heldout_records": int(len(sel)),
        "nsamples_draws": int(nsamples),
        "expected_base_logit": round(det_base, 6),
        "mean_completeness_mae_logit": round(float(np.mean(np.abs(det_residual))), 6),
        "max_completeness_abs_logit": round(float(np.max(np.abs(det_residual))), 6),
        "branch_a_channel_importance": ranked_dict(BRANCH_A_FEATURE_NAMES, wf_imp),
        "branch_b_station_feature_importance": ranked_dict(BRANCH_B_FEATURE_NAMES, nf_imp),
        "branch_c_physics_feature_importance": ranked_dict(BRANCH_C_FEATURE_NAMES, pf_imp),
        "magnitude_shap": {
            "evaluated_earthquake_records": int(len(mag_local_idx)),
            "expected_base_mw": round(mag_base, 6),
            "mean_completeness_mae_mw": round(float(np.mean(np.abs(mag_residual))), 6),
            "max_completeness_abs_mw": round(float(np.max(np.abs(mag_residual))), 6),
            "branch_a_channel_importance": ranked_dict(BRANCH_A_FEATURE_NAMES, mag_wf_imp),
            "branch_b_station_feature_importance": ranked_dict(BRANCH_B_FEATURE_NAMES, mag_nf_imp),
            "branch_c_physics_feature_importance": ranked_dict(BRANCH_C_FEATURE_NAMES, mag_pf_imp),
        },
    }

    if include_raw_explanations:
        det_expl = shap.Explanation(
            values=det_grouped,
            base_values=np.full(len(sel), det_base, dtype=np.float64),
            data=grouped_data,
            feature_names=list(GROUPED_FEATURE_NAMES),
        )
        mag_expl = shap.Explanation(
            values=mag_grouped,
            base_values=np.full(len(mag_local_idx), mag_base, dtype=np.float64),
            data=grouped_data[mag_local_idx],
            feature_names=list(GROUPED_FEATURE_NAMES),
        )
        out["_artifacts"] = {
            "selected_indices": sel,
            "det_explanation": det_expl,
            "mag_explanation": mag_expl,
            "det_wf_shap": det_wf,  # (N_eval, 6, 16)
            "temporal_attention": mean_temporal_attention,  # (N_eval, 16)
            "det_pred": det_pred,
            "det_residual": det_residual,
            "heldout_mw": heldout_tensors["future_max_mw"][sel],
        }
    return out


# Backward-compatible alias
compute_integrated_gradients_heldout = compute_shap_attributions_heldout


def export_xai_report_and_figures(
    ensemble: DeepSeismicEnsemble,
    heldout_tensors: dict[str, np.ndarray],
    adj_norm: np.ndarray,
    output_dir: Path,
    figures_dir: Path,
    background_tensors: dict[str, np.ndarray] | None = None,
    target_col: int = 2,
    target_label: str = "Mw>=5.0",
    nsamples: int = 128,
    max_eval_records: int = 64,
) -> dict[str, Any]:
    """
    Generates `xai_report.json` and 7 publication-grade SHAP & modality-gate figures
    in `figures_dir` strictly on held-out test-fold records using `https://github.com/shap/shap`.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    strat_gates = compute_stratified_gate_attributions(
        ensemble, heldout_tensors, adj_norm, primary_col=target_col
    )
    shap_summary = compute_shap_attributions_heldout(
        ensemble,
        heldout_tensors,
        adj_norm,
        background_tensors=background_tensors,
        target_col=target_col,
        nsamples=nsamples,
        n_background=48,
        max_eval_records=max_eval_records,
        include_raw_explanations=True,
    )
    art = shap_summary.pop("_artifacts")
    det_expl: shap.Explanation = art["det_explanation"]
    mag_expl: shap.Explanation = art["mag_explanation"]
    det_wf_shap: np.ndarray = art["det_wf_shap"]
    temp_att: np.ndarray = art["temporal_attention"]
    heldout_mw: np.ndarray = art["heldout_mw"]

    exported_figs: list[str] = []

    # 1. Official SHAP Beeswarm Summary Plot — Detection (`Mw >= 5.0` Logit)
    plt.close("all")
    plt.figure(figsize=(10.5, 6.5))
    shap.plots.beeswarm(det_expl, max_display=14, show=False, plot_size=None)
    plt.title(f"SHAP Beeswarm Summary — Held-Out {target_label} Exceedance Logit", fontsize=12, pad=12)
    f1 = figures_dir / "shap_beeswarm_detection.png"
    plt.gcf().savefig(f1, dpi=240, bbox_inches="tight")
    plt.close("all")
    exported_figs.append(f1.name)

    # 2. Official SHAP Beeswarm Summary Plot — Peak Magnitude (`Mw` Units)
    plt.figure(figsize=(10.5, 6.5))
    shap.plots.beeswarm(mag_expl, max_display=14, show=False, plot_size=None)
    plt.title("SHAP Beeswarm Summary — Held-Out Peak Magnitude (Mw Units)", fontsize=12, pad=12)
    f2 = figures_dir / "shap_beeswarm_magnitude.png"
    plt.gcf().savefig(f2, dpi=240, bbox_inches="tight")
    plt.close("all")
    exported_figs.append(f2.name)

    # 3. Official SHAP Global Bar Plot Comparison (Detection vs Magnitude)
    fig, (ax_b1, ax_b2) = plt.subplots(1, 2, figsize=(15, 6))
    shap.plots.bar(det_expl, max_display=12, ax=ax_b1, show=False)
    ax_b1.set_title(f"(a) Global Mean |SHAP| — {target_label} Logit", fontsize=11)
    shap.plots.bar(mag_expl, max_display=12, ax=ax_b2, show=False)
    ax_b2.set_title("(b) Global Mean |SHAP| — Peak Magnitude (Mw)", fontsize=11)
    f3 = figures_dir / "shap_bar_global_importance.png"
    fig.tight_layout()
    fig.savefig(f3, dpi=240, bbox_inches="tight")
    plt.close("all")
    exported_figs.append(f3.name)

    # 4. Official SHAP Local Waterfall Plot — Strongest Held-Out Earthquake
    strong_idx = int(np.argmax(heldout_mw))
    plt.figure(figsize=(10, 6.2))
    shap.plots.waterfall(det_expl[strong_idx], max_display=12, show=False)
    plt.title(
        f"Local SHAP Waterfall ({target_label} Logit) — Held-Out Peak Mw = {heldout_mw[strong_idx]:.2f} "
        f"(Residual = {art['det_residual'][strong_idx]:+.4f})",
        fontsize=11,
        pad=12,
    )
    f4 = figures_dir / "shap_waterfall_local_strong_eq.png"
    plt.gcf().savefig(f4, dpi=240, bbox_inches="tight")
    plt.close("all")
    exported_figs.append(f4.name)

    # 5. Official SHAP Dependence Scatter Plots (Top-4 Multi-Modal Features)
    mean_abs_cols = np.mean(np.abs(det_expl.values), axis=0)
    top4_idx = np.argsort(-mean_abs_cols)[:4]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    for ax_s, feat_i in zip(axes.ravel(), top4_idx):
        feat_name = GROUPED_FEATURE_NAMES[int(feat_i)]
        shap.plots.scatter(det_expl[:, feat_name], color=det_expl, ax=ax_s, show=False)
        ax_s.set_title(f"SHAP Dependence: {feat_name}", fontsize=10.5)
    f5 = figures_dir / "shap_dependence_scatter.png"
    fig.tight_layout()
    fig.savefig(f5, dpi=240, bbox_inches="tight")
    plt.close("all")
    exported_figs.append(f5.name)

    # 6. Branch A Temporal |SHAP| Heatmap & Learned BiGRU Attention vs SHAP Comparison
    fig, (ax_h, ax_a) = plt.subplots(2, 1, figsize=(11, 7.5), gridspec_kw={"height_ratios": [1.35, 1.0]})
    mean_abs_wf = np.mean(np.abs(det_wf_shap), axis=0)  # (6, 16)
    im = ax_h.imshow(mean_abs_wf, aspect="auto", cmap="magma")
    ax_h.set_yticks(np.arange(len(BRANCH_A_FEATURE_NAMES)))
    ax_h.set_yticklabels(list(BRANCH_A_FEATURE_NAMES), fontsize=9)
    step_labels = [f"t-{15 - k}" if k < 15 else "t0 (origin)" for k in range(16)]
    ax_h.set_xticks(np.arange(16))
    ax_h.set_xticklabels(step_labels, rotation=30, ha="right", fontsize=8.5)
    ax_h.set_title(f"(a) Branch A Causal Kinematic Sequence Mean |SHAP| Heatmap ({target_label} Logit)", fontsize=11)
    fig.colorbar(im, ax=ax_h, label="Mean |SHAP| (Logit)")

    steps_x = np.arange(16)
    temporal_shap_sum = np.mean(np.sum(np.abs(det_wf_shap), axis=1), axis=0)  # (16,)
    mean_att_curve = np.mean(temp_att, axis=0)  # (16,)
    ax_a.plot(steps_x, temporal_shap_sum / max(np.sum(temporal_shap_sum), 1e-12), "o-", color="#1f77b4", lw=2.0, label="Normalized Temporal |SHAP| Share")
    ax_a.plot(steps_x, mean_att_curve, "s--", color="#d62728", lw=2.0, label="Learned BiGRU Attention Weight (Not SHAP)")
    ax_a.set_xticks(steps_x)
    ax_a.set_xticklabels(step_labels, rotation=30, ha="right", fontsize=8.5)
    ax_a.set_ylabel("Normalized Temporal Weight")
    ax_a.set_title("(b) Branch A Temporal |SHAP| Attribution vs Learned BiGRU Pooling Attention", fontsize=11)
    ax_a.grid(True, linestyle=":", alpha=0.6)
    ax_a.legend(loc="upper left", fontsize=9)
    f6 = figures_dir / "shap_branch_a_temporal_and_attention.png"
    fig.tight_layout()
    fig.savefig(f6, dpi=240, bbox_inches="tight")
    plt.close("all")
    exported_figs.append(f6.name)

    # 7. Combined Modality Gate-Weight Regimes & Top-12 Grouped |SHAP| Overview
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8))
    regimes = ["Mw_lt_4.5", "4.5_le_Mw_lt_5.0", "Mw_ge_5.0"]
    regime_titles = ["Mw < 4.5", "4.5 <= Mw < 5.0", "Mw >= 5.0"]
    valid_regimes = [r for r in regimes if strat_gates.get(r, {}).get("count", 0) > 0]
    valid_titles = [t for r, t in zip(regimes, regime_titles) if r in valid_regimes]

    x_pos = np.arange(len(valid_regimes))
    width = 0.25
    b_keys = [
        ("branch_a_kinematic_seq", "Branch A (Kinematic Seq)", "#4c72b0"),
        ("branch_b_geodesic_gnn", "Branch B (3D Station GNN)", "#55a868"),
        ("branch_c_catalog_etas", "Branch C (Catalog / ETAS)", "#c44e52"),
    ]
    for offset_idx, (bk, blabel, bcol) in enumerate(b_keys):
        vals = [strat_gates[r]["mean"][bk] for r in valid_regimes]
        ax1.bar(x_pos + (offset_idx - 1) * width, vals, width=width, label=blabel, color=bcol, alpha=0.85)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(valid_titles)
    ax1.set_ylabel("Mean Softmax Gate Weight")
    ax1.set_ylim(0.0, 1.0)
    ax1.set_title("Held-Out Modality Gate Weights by Magnitude Regime")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax1.legend(fontsize=8.5)

    top12_order = np.argsort(-mean_abs_cols)[:12][::-1]
    ax2.barh(
        [GROUPED_FEATURE_NAMES[int(i)] for i in top12_order],
        [float(mean_abs_cols[int(i)]) for i in top12_order],
        color="#2b5c8f",
        alpha=0.88,
    )
    ax2.set_xlabel(f"Mean |SHAP| ({target_label} Logit)")
    ax2.set_title(f"Top-12 Held-Out SHAP Feature Attributions ({target_label})")
    ax2.grid(True, axis="x", linestyle=":", alpha=0.6)

    f7 = figures_dir / "xai_feature_and_gate_attributions.png"
    fig.tight_layout()
    fig.savefig(f7, dpi=240, bbox_inches="tight")
    plt.close("all")
    exported_figs.append(f7.name)

    report = {
        "evaluated_split": "held_out_final_walk_forward_test_fold",
        "explained_target": target_label,
        "xai_engine": f"shap {shap.__version__} (https://github.com/shap/shap)",
        "stratified_modality_gate_weights": strat_gates,
        "shap_attributions": shap_summary,
        "figures_exported": exported_figs,
    }
    (output_dir / "xai_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
