"""
Official `timeseriesAI/tsai` (`https://github.com/timeseriesAI/tsai`) BiLSTM Catalog Pipeline
===========================================================================================
Replaces the standalone custom PyTorch BiLSTM scripts in `bilstm new updated/` with verified
official `tsai` bidirectional recurrent architectures (`LSTMPlus` and `LSTM_FCNPlus`) over
strictly causal 20-event catalog sequences `(N, 10, 20)`:
  - Enforces strict chronological sorting & target/input boundary purging (`gap = seq_len`).
  - Fits median imputation + StandardScaler exclusively on unique training-input events.
  - Evaluates both the Full Chronological 70/15/15 Split and the Modern Regime (2020-2024) Split.
  - Computes official `shap.GradientExplainer` feature attributions (`shap.plots.beeswarm`).
  - Exports `tsai_bilstm_report.json` and 3 diagnostic figures under `tsai_bilstm_results/`.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import tsai
from tsai.models.RNNPlus import LSTMPlus
from tsai.models.RNN_FCNPlus import LSTM_FCNPlus

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT_CANDIDATE = SCRIPT_DIR.parent
if str(REPO_ROOT_CANDIDATE) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_CANDIDATE))

from seismic_fusion.config import resolve_repo_root


FEATURE_NAMES: tuple[str, ...] = (
    "historical_magnitude",
    "historical_depth_km",
    "historical_latitude_deg",
    "historical_longitude_deg",
    "inter_event_days",
    "event_rate_30d",
    "mean_magnitude_20",
    "std_magnitude_20",
    "mean_depth_20_km",
    "std_depth_20_km",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_ml_seq20_dataset(
    repo_root: Path,
    seq_len: int = 20,
    csv_rel_path: str = "ncs_dataset.csv",
) -> dict[str, Any]:
    """
    Loads `ncs_dataset.csv` directly and builds strictly causal `(N, 10, seq_len)` ML-catalog
    sequences in `tsai`'s channels-first tensor convention without touching future targets.
    """
    csv_path = repo_root / csv_rel_path
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing catalog CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    required = {"origin_time_utc", "Lat", "Long", "Depth_km", "Magnitude_Value", "Magnitude_Type", "source_id"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Catalog CSV missing required columns: {missing}")

    timestamps = pd.to_datetime(
        df["origin_time_utc"].astype(str).str.replace(" UTC", "", regex=False),
        format="mixed",
        utc=True,
        errors="coerce",
    )
    types = df["Magnitude_Type"].astype(str).str.strip().str.upper()
    mag = pd.to_numeric(df["Magnitude_Value"], errors="coerce")
    depth = pd.to_numeric(df["Depth_km"], errors="coerce")
    lat = pd.to_numeric(df["Lat"], errors="coerce")
    lon = pd.to_numeric(df["Long"], errors="coerce")

    eligible = (
        (types == "ML")
        & timestamps.notna()
        & np.isfinite(mag)
        & np.isfinite(depth)
        & lat.between(-90.0, 90.0)
        & lon.between(-180.0, 180.0)
        & df["source_id"].astype(str).str.strip().ne("")
    )
    tied = eligible & timestamps[eligible].duplicated(keep=False).reindex(df.index, fill_value=False)
    keep = eligible & (~tied)

    cat = pd.DataFrame(
        {
            "source_id": df.loc[keep, "source_id"].astype(str).to_numpy(),
            "time": timestamps.loc[keep].to_numpy(),
            "magnitude": mag.loc[keep].to_numpy(dtype=np.float64),
            "depth_km": depth.loc[keep].to_numpy(dtype=np.float64),
            "latitude_deg": lat.loc[keep].to_numpy(dtype=np.float64),
            "longitude_deg": lon.loc[keep].to_numpy(dtype=np.float64),
        }
    )
    cat["time"] = pd.to_datetime(cat["time"], utc=True)
    cat = cat.sort_values("time", kind="mergesort").reset_index(drop=True)
    time_ns = cat["time"].astype("int64").to_numpy()
    if not np.all(np.diff(time_ns) > 0):
        raise AssertionError("Retained ML catalog timestamps must be strictly increasing.")

    thirty_days_ns = np.int64(30 * 86400 * 1_000_000_000)
    starts_30d = np.searchsorted(time_ns, time_ns - thirty_days_ns, side="right")
    mag_s = cat["magnitude"]
    depth_s = cat["depth_km"]
    inter_days = cat["time"].diff().dt.total_seconds().to_numpy(dtype=np.float64) / 86400.0
    rate_30d = (np.arange(len(cat), dtype=np.float64) - starts_30d + 1.0) / 30.0

    feat_mat = np.column_stack(
        [
            mag_s.to_numpy(dtype=np.float64),
            depth_s.to_numpy(dtype=np.float64),
            cat["latitude_deg"].to_numpy(dtype=np.float64),
            cat["longitude_deg"].to_numpy(dtype=np.float64),
            inter_days,
            rate_30d,
            mag_s.rolling(20, min_periods=1).mean().to_numpy(dtype=np.float64),
            mag_s.rolling(20, min_periods=1).std(ddof=0).fillna(0.0).to_numpy(dtype=np.float64),
            depth_s.rolling(20, min_periods=1).mean().to_numpy(dtype=np.float64),
            depth_s.rolling(20, min_periods=1).std(ddof=0).fillna(0.0).to_numpy(dtype=np.float64),
        ]
    )

    n_events = len(cat)
    n_samples = n_events - seq_len
    if n_samples < 64:
        raise ValueError(f"Insufficient retained ML events ({n_events}) for seq_len={seq_len}.")

    # Channels-first layout `(N, C=10, L=20)` required natively by `tsai`
    x_raw = np.empty((n_samples, len(FEATURE_NAMES), seq_len), dtype=np.float64)
    recent5_mean = np.empty(n_samples, dtype=np.float64)
    recent20_mean = np.empty(n_samples, dtype=np.float64)

    mag_np = mag_s.to_numpy(dtype=np.float64)
    for t in range(seq_len, n_events):
        idx = t - seq_len
        x_raw[idx] = feat_mat[t - seq_len : t].T
        recent5_mean[idx] = float(np.mean(mag_np[t - 5 : t]))
        recent20_mean[idx] = float(np.mean(mag_np[t - seq_len : t]))

    target_times = cat["time"].iloc[seq_len:].reset_index(drop=True)
    return {
        "source_csv_sha256": _sha256_file(csv_path),
        "raw_rows": int(len(df)),
        "retained_ml_events": int(n_events),
        "seq_len": int(seq_len),
        "feature_names": FEATURE_NAMES,
        "event_features": feat_mat,
        "X_raw": x_raw,
        "y": mag_np[seq_len:].astype(np.float64),
        "recent5_mean": recent5_mean,
        "recent20_mean": recent20_mean,
        "target_years": target_times.dt.year.to_numpy(dtype=np.int32),
        "target_times_iso": target_times.dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy(),
    }


def _fit_transform_train_only(
    ds: dict[str, Any],
    tr_sample_idx: np.ndarray,
    va_sample_idx: np.ndarray,
    te_sample_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Fits median imputation & StandardScaler solely on unique catalog events in `tr_sample_idx`."""
    seq_len = int(ds["seq_len"])
    unique_tr_events = np.unique(
        np.concatenate([np.arange(int(i), int(i) + seq_len) for i in tr_sample_idx])
    )
    fit_rows = ds["event_features"][unique_tr_events]  # (U, C)
    medians = np.nanmedian(fit_rows, axis=0)
    fit_filled = np.where(np.isnan(fit_rows), medians[None, :], fit_rows)
    mean = np.mean(fit_filled, axis=0)
    scale = np.std(fit_filled, axis=0, ddof=0)
    scale = np.where(scale <= 1e-12, 1.0, scale)

    def scale_subset(indices: np.ndarray) -> np.ndarray:
        sub = ds["X_raw"][indices].copy()  # (M, C, L)
        nan_mask = np.isnan(sub)
        if np.any(nan_mask):
            sub = np.where(nan_mask, medians[None, :, None], sub)
        return ((sub - mean[None, :, None]) / scale[None, :, None]).astype(np.float32)

    return (
        scale_subset(tr_sample_idx),
        scale_subset(va_sample_idx),
        scale_subset(te_sample_idx),
        int(len(unique_tr_events)),
    )


def _compute_reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    err = p - y
    tss = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - np.sum(err**2) / max(tss, 1e-12))
    hi = y >= 4.5
    return {
        "n": int(len(y)),
        "mae": round(float(np.mean(np.abs(err))), 6),
        "rmse": round(float(np.sqrt(np.mean(err**2))), 6),
        "r2": round(r2, 6),
        "pred_mean": round(float(np.mean(p)), 4),
        "pred_sd": round(float(np.std(p)), 4),
        "actual_mean": round(float(np.mean(y)), 4),
        "actual_sd": round(float(np.std(y)), 4),
        "pred_actual_sd_ratio": round(float(np.std(p) / max(np.std(y), 1e-8)), 4),
        "high_ml_ge_4.5_n": int(np.sum(hi)),
        "high_ml_ge_4.5_mae": round(float(np.mean(np.abs(err[hi]))), 6) if np.any(hi) else None,
        "high_ml_ge_4.5_underprediction_rate": round(float(np.mean(err[hi] < 0.0)), 4) if np.any(hi) else None,
    }


def _train_tsai_architecture(
    arch_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    seed: int = 42,
    max_epochs: int = 35,
    patience: int = 8,
) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    c_in, seq_len = int(X_tr.shape[1]), int(X_tr.shape[2])
    if arch_name == "tsai_LSTMPlus_BiLSTM":
        model: nn.Module = LSTMPlus(
            c_in=c_in,
            c_out=1,
            seq_len=seq_len,
            hidden_size=64,
            n_layers=2,
            bidirectional=True,
            rnn_dropout=0.25,
            fc_dropout=0.25,
        )
    elif arch_name == "tsai_LSTM_FCNPlus_BiLSTM":
        model = LSTM_FCNPlus(
            c_in=c_in,
            c_out=1,
            seq_len=seq_len,
            hidden_size=64,
            rnn_layers=2,
            bidirectional=True,
            rnn_dropout=0.25,
            fc_dropout=0.25,
            se=8,
        )
    else:
        raise ValueError(f"Unknown tsai architecture: {arch_name}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())

    tr_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32)))
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(tr_ds, batch_size=128, shuffle=True, generator=gen)

    x_va_t = torch.from_numpy(X_va).to(device)
    y_va_t = torch.from_numpy(y_va.astype(np.float32)).to(device)
    x_te_t = torch.from_numpy(X_te).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    loss_fn = nn.HuberLoss(delta=1.0)

    best_val_mae = float("inf")
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stale = 0
    train_losses: list[float] = []
    val_losses: list[float] = []
    t0 = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_n = 0
        for bx, by in loader:
            if bx.size(0) < 2:  # Guard BatchNorm1d inside tsai LSTM_FCNPlus
                continue
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(bx).squeeze(-1)
            loss = loss_fn(pred, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_loss += float(loss.item()) * bx.size(0)
            ep_n += int(bx.size(0))
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_pred = model(x_va_t).squeeze(-1)
            va_loss = float(loss_fn(va_pred, y_va_t).item())
            va_mae = float(torch.mean(torch.abs(va_pred - y_va_t)).item())

        train_losses.append(round(ep_loss / max(ep_n, 1), 6))
        val_losses.append(round(va_loss, 6))

        if va_mae < best_val_mae - 1e-4:
            best_val_mae = va_mae
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    elapsed = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_pred_np = model(x_va_t).squeeze(-1).cpu().numpy()
        te_pred_np = model(x_te_t).squeeze(-1).cpu().numpy()

    return {
        "architecture": arch_name,
        "parameters": int(n_params),
        "best_epoch": int(best_epoch),
        "epochs_run": int(len(train_losses)),
        "fit_seconds": round(elapsed, 2),
        "train_huber_curve": train_losses,
        "val_huber_curve": val_losses,
        "val_metrics": _compute_reg_metrics(y_va, va_pred_np),
        "_va_pred": va_pred_np,
        "_te_pred": te_pred_np,
        "_model": model,
    }


def _evaluate_protocol(
    protocol_name: str,
    ds: dict[str, Any],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
) -> dict[str, Any]:
    X_tr, X_va, X_te, unique_fit_events = _fit_transform_train_only(ds, tr_idx, va_idx, te_idx)
    y_tr = ds["y"][tr_idx]
    y_va = ds["y"][va_idx]
    y_te = ds["y"][te_idx]

    tr_mean = float(np.mean(y_tr))
    tr_median = float(np.median(y_tr))
    baselines_test = {
        "train_mean": _compute_reg_metrics(y_te, np.full_like(y_te, tr_mean)),
        "train_median": _compute_reg_metrics(y_te, np.full_like(y_te, tr_median)),
        "recent5_mean": _compute_reg_metrics(y_te, ds["recent5_mean"][te_idx]),
        "recent20_mean": _compute_reg_metrics(y_te, ds["recent20_mean"][te_idx]),
    }

    candidates = []
    for arch in ("tsai_LSTMPlus_BiLSTM", "tsai_LSTM_FCNPlus_BiLSTM"):
        res = _train_tsai_architecture(arch, X_tr, y_tr, X_va, y_va, X_te)
        res["test_metrics"] = _compute_reg_metrics(y_te, res["_te_pred"])
        candidates.append(res)

    best_cand = min(candidates, key=lambda c: c["val_metrics"]["mae"])
    return {
        "protocol": protocol_name,
        "split_sizes": {
            "train": int(len(tr_idx)),
            "validation": int(len(va_idx)),
            "test_holdout": int(len(te_idx)),
            "unique_training_events_scaled": unique_fit_events,
            "train_range_utc": [str(ds["target_times_iso"][tr_idx[0]]), str(ds["target_times_iso"][tr_idx[-1]])],
            "val_range_utc": [str(ds["target_times_iso"][va_idx[0]]), str(ds["target_times_iso"][va_idx[-1]])],
            "test_range_utc": [str(ds["target_times_iso"][te_idx[0]]), str(ds["target_times_iso"][te_idx[-1]])],
        },
        "selected_by_validation": best_cand["architecture"],
        "models": {
            c["architecture"]: {k: v for k, v in c.items() if not k.startswith("_")}
            for c in candidates
        },
        "baselines_test": baselines_test,
        "_best": best_cand,
        "_X_tr": X_tr,
        "_X_te": X_te,
        "_y_te": y_te,
    }


def _compute_tsai_shap_and_plots(
    best_model: nn.Module,
    X_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    te_pred: np.ndarray,
    best_curves: dict[str, dict[str, Any]],
    plots_dir: Path,
) -> dict[str, Any]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    device = next(best_model.parameters()).device

    class _TSAIScalarWrapper(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner.eval()
            for p in self.inner.parameters():
                p.requires_grad_(False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.inner(x).reshape(x.size(0), 1)

    wrapper = _TSAIScalarWrapper(best_model).to(device).eval()
    bg_idx = np.linspace(0, len(X_tr) - 1, min(48, len(X_tr)), dtype=np.int64)
    ev_idx = np.linspace(0, len(X_te) - 1, min(64, len(X_te)), dtype=np.int64)

    bg_t = torch.from_numpy(X_tr[bg_idx]).to(device)
    ev_t = torch.from_numpy(X_te[ev_idx]).to(device)

    prev_cudnn = torch.backends.cudnn.enabled
    if device.type == "cuda":
        torch.backends.cudnn.enabled = False
    try:
        explainer = shap.GradientExplainer(wrapper, bg_t, batch_size=96, local_smoothing=0)
        raw_shap = explainer.shap_values(ev_t, nsamples=96, rseed=20261202)
    finally:
        if device.type == "cuda":
            torch.backends.cudnn.enabled = prev_cudnn

    vals = np.asarray(raw_shap[0] if isinstance(raw_shap, list) else raw_shap, dtype=np.float64)
    if vals.ndim == 4 and vals.shape[-1] == 1:
        vals = vals[..., 0]  # (N_eval, 10, 20)

    with torch.no_grad():
        base_val = float(wrapper(bg_t).mean().item())
        pred_ev = wrapper(ev_t).cpu().numpy().ravel()

    grouped_vals = vals.sum(axis=2)                 # (N_eval, 10)
    grouped_data = X_te[ev_idx][:, :, -1]           # Most recent historical step values
    residual = pred_ev - base_val - grouped_vals.sum(axis=1)
    imp = np.mean(np.abs(grouped_vals), axis=0)
    ranked_imp = {
        k: round(float(v), 6)
        for k, v in sorted(zip(FEATURE_NAMES, imp.tolist()), key=lambda kv: kv[1], reverse=True)
    }

    expl = shap.Explanation(
        values=grouped_vals,
        base_values=np.full(len(ev_idx), base_val, dtype=np.float64),
        data=grouped_data,
        feature_names=list(FEATURE_NAMES),
    )

    # 1. Official SHAP Beeswarm Plot
    plt.close("all")
    plt.figure(figsize=(10, 5.8))
    shap.plots.beeswarm(expl, max_display=10, show=False, plot_size=None)
    plt.title("tsai BiLSTM Next-Event Magnitude — Held-Out SHAP Beeswarm (ML Units)", fontsize=11.5, pad=10)
    f_beeswarm = plots_dir / "tsai_bilstm_shap_beeswarm.png"
    plt.gcf().savefig(f_beeswarm, dpi=220, bbox_inches="tight")
    plt.close("all")

    # 2. Training & Validation Huber Loss Curves
    fig, axes = plt.subplots(1, len(best_curves), figsize=(11.5, 4.5))
    if len(best_curves) == 1:
        axes = [axes]
    for ax, (name, info) in zip(axes, best_curves.items()):
        ep = np.arange(1, len(info["train_huber_curve"]) + 1)
        ax.plot(ep, info["train_huber_curve"], label="Train Huber", lw=2.0)
        ax.plot(ep, info["val_huber_curve"], label="Val Huber", lw=2.0)
        ax.axvline(info["best_epoch"], color="crimson", linestyle="--", lw=1.4, label=f"Best Epoch ({info['best_epoch']})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Huber Loss (delta=1.0)")
        ax.set_title(f"{name}\n(Val MAE={info['val_metrics']['mae']:.4f}, Test MAE={info['test_metrics']['mae']:.4f})")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=8.5)
    f_curves = plots_dir / "tsai_bilstm_training_curves.png"
    fig.tight_layout()
    fig.savefig(f_curves, dpi=220)
    plt.close(fig)

    # 3. Actual vs Predicted Scatter on Held-Out Test Split
    fig, ax = plt.subplots(figsize=(6.5, 6.0))
    ax.scatter(y_te, te_pred, s=16, alpha=0.45, color="#2b5c8f", label="Test Samples")
    lo = float(min(np.min(y_te), np.min(te_pred)) - 0.2)
    hi = float(max(np.max(y_te), np.max(te_pred)) + 0.2)
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.5, label="Ideal 1:1")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Observed Next-Event Magnitude (ML)")
    ax.set_ylabel("Predicted Magnitude (ML)")
    ax.set_title("tsai BiLSTM Held-Out Predictions vs Actual ML")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    f_scatter = plots_dir / "tsai_bilstm_actual_vs_predicted.png"
    fig.tight_layout()
    fig.savefig(f_scatter, dpi=220)
    plt.close(fig)

    return {
        "shap_version": shap.__version__,
        "explainer": "shap.GradientExplainer",
        "evaluated_test_records": int(len(ev_idx)),
        "background_records": int(len(bg_idx)),
        "expected_base_ml": round(base_val, 6),
        "mean_completeness_mae_ml": round(float(np.mean(np.abs(residual))), 6),
        "feature_importance_mean_abs_shap": ranked_imp,
        "plots": [f_curves.name, f_scatter.name, f_beeswarm.name],
    }


def run_tsai_bilstm_suite(repo_root: Path | None = None) -> dict[str, Any]:
    root = repo_root or resolve_repo_root(SCRIPT_DIR)
    ds = build_ml_seq20_dataset(root, seq_len=20)
    n = len(ds["y"])
    gap = ds["seq_len"]

    # Protocol 1: Full Chronological 70 / 15 / 15 Split with input/target purge gap
    val_start = int(round(0.70 * n))
    test_start = int(round(0.85 * n))
    tr_full = np.arange(0, val_start - gap, dtype=np.int64)
    va_full = np.arange(val_start, test_start - gap, dtype=np.int64)
    te_full = np.arange(test_start, n, dtype=np.int64)

    res_full = _evaluate_protocol("full_chronological_70_15_15", ds, tr_full, va_full, te_full)

    # Protocol 2: Modern Regime Split (2020-2024)
    yrs = ds["target_years"]
    tr_mod = np.flatnonzero((yrs >= 2020) & (yrs <= 2022))
    va_mod_all = np.flatnonzero(yrs == 2023)
    te_mod_all = np.flatnonzero(yrs == 2024)
    va_mod = va_mod_all[va_mod_all >= (int(tr_mod[-1]) + gap)]
    te_mod = te_mod_all[te_mod_all >= (int(va_mod[-1]) + gap)]

    res_mod = _evaluate_protocol("modern_regime_2020_2024", ds, tr_mod, va_mod, te_mod)

    out_dir = root / "bilstm new updated" / "tsai_bilstm_results"
    plots_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    shap_summary = _compute_tsai_shap_and_plots(
        best_model=res_full["_best"]["_model"],
        X_tr=res_full["_X_tr"],
        X_te=res_full["_X_te"],
        y_te=res_full["_y_te"],
        te_pred=res_full["_best"]["_te_pred"],
        best_curves=res_full["models"],
        plots_dir=plots_dir,
    )

    report = {
        "tsai_version": tsai.__version__,
        "torch_version": torch.__version__,
        "source_csv_sha256": ds["source_csv_sha256"],
        "catalog_summary": {
            "raw_rows": ds["raw_rows"],
            "retained_ml_events": ds["retained_ml_events"],
            "total_seq20_samples": n,
            "input_shape_per_sample": [len(FEATURE_NAMES), ds["seq_len"]],
            "features": list(FEATURE_NAMES),
        },
        "protocols": {
            "full_chronological_70_15_15": {
                k: v for k, v in res_full.items() if not k.startswith("_")
            },
            "modern_regime_2020_2024": {
                k: v for k, v in res_mod.items() if not k.startswith("_")
            },
        },
        "shap_explanation": shap_summary,
    }
    out_path = out_dir / "tsai_bilstm_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    report = run_tsai_bilstm_suite()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
