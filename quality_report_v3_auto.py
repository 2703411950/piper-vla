#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import math
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import cv2  # type: ignore
    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False

try:
    from PIL import Image as PILImage  # type: ignore
    _HAS_PIL = True
except Exception:
    _HAS_PIL = False


# --------------------------
# IO
# --------------------------
def safe_mkdir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def load_parquet_v3(root: Path) -> pd.DataFrame:
    p = root / "data" / "chunk-000" / "file-000.parquet"
    if not p.exists():
        raise FileNotFoundError(f"parquet not found: {p}")
    return pd.read_parquet(p)

def get_img_path_from_struct(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, dict):
        return str(x.get("path", "") or "")
    if hasattr(x, "as_py"):
        try:
            d = x.as_py()
            if isinstance(d, dict):
                return str(d.get("path", "") or "")
        except Exception:
            pass
    try:
        if hasattr(x, "get"):
            return str(x.get("path", "") or "")
    except Exception:
        pass
    return ""

def read_image_any(abs_path: Path) -> Optional[np.ndarray]:
    if not abs_path.exists():
        return None
    if _HAS_CV2:
        return cv2.imread(str(abs_path), cv2.IMREAD_UNCHANGED)
    if _HAS_PIL:
        return np.array(PILImage.open(str(abs_path)))
    return None


# --------------------------
# Auto-detect image columns
# --------------------------
def detect_image_cols(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Return (rgb_cols, depth_cols) from columns that start with observation.images.
    Heuristic:
      - contains 'depth' -> depth
      - otherwise -> rgb
    """
    img_cols = [c for c in df.columns if c.startswith("observation.images.")]
    rgb_cols, dep_cols = [], []
    for c in img_cols:
        if "depth" in c.lower():
            dep_cols.append(c)
        else:
            rgb_cols.append(c)
    return rgb_cols, dep_cols


# --------------------------
# Metrics
# --------------------------
def compute_missing_rate_series(df: pd.DataFrame, cols: List[str]) -> Dict[str, float]:
    n = len(df)
    out = {}
    for c in cols:
        paths = df[c].map(get_img_path_from_struct)
        out[c] = float((paths == "").sum()) / max(n, 1)
    return out

def compute_dt_stats(df: pd.DataFrame) -> Dict[str, float]:
    ts = df["timestamp"].astype(float).to_numpy()
    if len(ts) < 2:
        return {"mean_dt": float("nan"), "std_dt": float("nan"), "p95_dt": float("nan")}
    dts = np.diff(ts)
    dts = dts[np.isfinite(dts)]
    if len(dts) == 0:
        return {"mean_dt": float("nan"), "std_dt": float("nan"), "p95_dt": float("nan")}
    return {
        "mean_dt": float(np.mean(dts)),
        "std_dt": float(np.std(dts)),
        "p95_dt": float(np.quantile(dts, 0.95)),
    }

def stack_list_column(df: pd.DataFrame, col: str, dim: int) -> np.ndarray:
    arr = np.zeros((len(df), dim), dtype=np.float32)
    for i, x in enumerate(df[col].values):
        if x is None:
            arr[i, :] = np.nan
            continue
        a = np.asarray(x, dtype=np.float32).reshape(-1)
        if len(a) != dim:
            arr[i, :] = np.nan
        else:
            arr[i, :] = a
    return arr

def compute_joint_speed_spike_rate(df: pd.DataFrame, state_dim: int = 14, thresh: Optional[float] = None) -> Dict[str, Any]:
    ts = df["timestamp"].astype(float).to_numpy()
    q = stack_list_column(df, "observation.state", state_dim)
    if len(ts) < 3:
        return {"threshold": float("nan"), "spike_rate_median": float("nan"), "spike_rate_per_dim": [float("nan")]*state_dim}

    dt = np.diff(ts)
    dq = np.diff(q, axis=0)
    dt_safe = np.where(dt == 0, np.nan, dt).reshape(-1, 1)
    v = np.abs(dq / dt_safe)  # [T-1, D]

    p99 = np.nanquantile(v, 0.99, axis=0)
    if thresh is None:
        base = float(np.nanmedian(p99))
        thresh = max(base * 2.0, 1e-6)

    spike_rate = np.nanmean((v > float(thresh)).astype(np.float32), axis=0)
    return {
        "threshold": float(thresh),
        "spike_rate_median": float(np.nanmedian(spike_rate)),
        "spike_rate_per_dim": spike_rate.astype(np.float32).tolist(),
    }

def sample_indices_evenly(n: int, k: int) -> np.ndarray:
    if n <= 0:
        return np.array([], dtype=np.int64)
    if k >= n:
        return np.arange(n, dtype=np.int64)
    return np.linspace(0, n - 1, k).round().astype(np.int64)

def rgb_quality_one_stream(root: Path, df: pd.DataFrame, col: str, sample_k: int = 120,
                           black_mean_thresh: float = 10.0, repeat_diff_thresh: float = 2.0) -> Dict[str, float]:
    paths = df[col].map(get_img_path_from_struct).to_numpy()
    n = len(paths)
    idxs = sample_indices_evenly(n, sample_k)
    if len(idxs) == 0:
        return {"n": 0, "black_rate": float("nan"), "repeat_rate": float("nan"), "blur_p10": float("nan")}

    means, diffs, blurs = [], [], []
    prev_small = None

    for j in idxs:
        rel = paths[j]
        if not rel:
            continue
        img = read_image_any(root / rel)
        if img is None:
            continue

        # gray
        if img.ndim == 2:
            gray = img.astype(np.float32)
        else:
            # BGR/RGB都无所谓：均值近似即可
            gray = img[..., 0].astype(np.float32) * 0.114 + img[..., 1].astype(np.float32) * 0.587 + img[..., 2].astype(np.float32) * 0.299

        means.append(float(np.mean(gray)))

        if _HAS_CV2:
            g8 = np.clip(gray, 0, 255).astype(np.uint8)
            lap = cv2.Laplacian(g8, cv2.CV_64F)
            blurs.append(float(lap.var()))
            small = cv2.resize(g8, (64, 48), interpolation=cv2.INTER_AREA)
        else:
            gx = np.diff(gray, axis=1)
            gy = np.diff(gray, axis=0)
            blurs.append(float(np.nanmean(gx * gx) + np.nanmean(gy * gy)))
            if _HAS_PIL:
                g8 = np.clip(gray, 0, 255).astype(np.uint8)
                small = np.array(PILImage.fromarray(g8).resize((64, 48)))
            else:
                small = None

        if prev_small is not None and small is not None:
            diffs.append(float(np.mean(np.abs(small.astype(np.float32) - prev_small.astype(np.float32)))))
        prev_small = small

    if len(means) == 0:
        return {"n": 0, "black_rate": float("nan"), "repeat_rate": float("nan"), "blur_p10": float("nan")}

    black_rate = float(np.mean((np.array(means) < black_mean_thresh).astype(np.float32)))
    repeat_rate = float(np.mean((np.array(diffs) < repeat_diff_thresh).astype(np.float32))) if len(diffs) else float("nan")
    blur_p10 = float(np.nanquantile(np.array(blurs, dtype=np.float32), 0.10)) if len(blurs) else float("nan")

    return {"n": int(len(means)), "black_rate": black_rate, "repeat_rate": repeat_rate, "blur_p10": blur_p10}

def depth_quality_one_stream(root: Path, df: pd.DataFrame, col: str, sample_k: int = 120) -> Dict[str, float]:
    paths = df[col].map(get_img_path_from_struct).to_numpy()
    n = len(paths)
    idxs = sample_indices_evenly(n, sample_k)
    if len(idxs) == 0:
        return {"n": 0, "valid_p10": float("nan"), "zero_p50": float("nan")}

    valids, zeros = [], []
    for j in idxs:
        rel = paths[j]
        if not rel:
            continue
        img = read_image_any(root / rel)
        if img is None:
            continue
        dep = img
        if dep.ndim != 2:
            dep = np.squeeze(dep)
        dep = dep.astype(np.uint16, copy=False)
        total = float(dep.size)
        z = float(np.sum(dep == 0)) / total
        v = float(np.sum(dep > 0)) / total
        zeros.append(z)
        valids.append(v)

    if len(valids) == 0:
        return {"n": 0, "valid_p10": float("nan"), "zero_p50": float("nan")}

    return {
        "n": int(len(valids)),
        "valid_p10": float(np.quantile(valids, 0.10)),
        "zero_p50": float(np.quantile(zeros, 0.50)),
    }


# --------------------------
# Scoring (0~100)
# --------------------------
def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))

def score_episode(miss_avg: float, std_dt: float, expected_dt: float, spike_rate_med: float,
                  rgb_black_avg: float, rgb_repeat_avg: float, rgb_blur_p10_avg: float,
                  dep_valid_p10_avg: float) -> Dict[str, float]:
    # completeness 25
    s_compl = 25.0 * clamp01(1.0 - miss_avg)

    # timing 15 (std_dt relative)
    if not np.isfinite(std_dt):
        s_timing = 0.0
    else:
        r = std_dt / max(expected_dt, 1e-6)
        s_timing = 15.0 * clamp01(1.0 - (r - 0.10) / (0.50 - 0.10))

    # kinematics 20
    if not np.isfinite(spike_rate_med):
        s_kin = 0.0
    else:
        s_kin = 20.0 * clamp01(1.0 - (spike_rate_med - 0.005) / (0.05 - 0.005))

    # rgb 20
    # black<=10%好，repeat<=20%好，blur_p10越高越好（log）
    s_black = clamp01(1.0 - rgb_black_avg / 0.10) if np.isfinite(rgb_black_avg) else 0.0
    s_repeat = clamp01(1.0 - rgb_repeat_avg / 0.20) if np.isfinite(rgb_repeat_avg) else 0.0
    s_blur = 0.0
    if np.isfinite(rgb_blur_p10_avg):
        s_blur = clamp01(math.log10(rgb_blur_p10_avg + 1.0) / 2.0)
    s_rgb = 20.0 * (0.45 * s_black + 0.35 * s_repeat + 0.20 * s_blur)

    # depth 20 (valid_p10)
    if not np.isfinite(dep_valid_p10_avg):
        s_dep = 0.0
    else:
        s_dep = 20.0 * clamp01((dep_valid_p10_avg - 0.20) / (0.80 - 0.20))

    total = s_compl + s_timing + s_kin + s_rgb + s_dep
    return {
        "score_total": float(total),
        "score_completeness": float(s_compl),
        "score_timing": float(s_timing),
        "score_kinematics": float(s_kin),
        "score_rgb": float(s_rgb),
        "score_depth": float(s_dep),
    }


# --------------------------
# Plots
# --------------------------
def savefig(path: Path):
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()

def plot_episode_scores(df_sum: pd.DataFrame, out: Path, topn: int = 50):
    d = df_sum.sort_values("score_total", ascending=False).head(topn)
    plt.figure(figsize=(12, 4.2))
    plt.bar(range(len(d)), d["score_total"].to_numpy())
    plt.xticks(range(len(d)), d["episode_index"].astype(int).to_list(), rotation=60, ha="right")
    plt.ylabel("score_total")
    plt.title(f"Top-{topn} episode scores (higher is better)")
    savefig(out)

def plot_missing_heatmap(df_sum: pd.DataFrame, miss_cols: List[str], out: Path, topn: int = 30):
    # 选最差 topn（缺帧高）
    d = df_sum.sort_values("missing_avg", ascending=False).head(topn).copy()
    mat = d[miss_cols].to_numpy(dtype=float)
    plt.figure(figsize=(12, 0.35*topn + 2.5))
    plt.imshow(mat, aspect="auto", interpolation="nearest")
    plt.colorbar(label="missing rate")
    plt.yticks(range(len(d)), d["episode_index"].astype(int).to_list())
    plt.xticks(range(len(miss_cols)), miss_cols, rotation=60, ha="right")
    plt.title(f"Missing-rate heatmap (worst {topn} episodes)")
    savefig(out)

def plot_dt_std(df_sum: pd.DataFrame, out: Path):
    d = df_sum.sort_values("dt_std", ascending=True)
    plt.figure(figsize=(12, 4.2))
    plt.plot(d["dt_std"].to_numpy(), linewidth=1.0)
    plt.ylabel("std(Δt)")
    plt.title("Δt std across episodes (lower is better)")
    savefig(out)


# --------------------------
# main
# --------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dataset root, e.g. ~/catkin_ws/recordings/lerobot_out")
    ap.add_argument("--sample_k", type=int, default=120, help="sample frames per stream per episode")
    ap.add_argument("--step_hz", type=float, default=None, help="override expected step_hz")
    ap.add_argument("--speed_thresh", type=float, default=None, help="fixed speed spike threshold (optional)")
    ap.add_argument("--max_episodes", type=int, default=0, help="0 means all; otherwise only first N episodes for speed")
    args = ap.parse_args()

    root = Path(os.path.expanduser(args.root)).resolve()
    df = load_parquet_v3(root)

    # expected dt
    if args.step_hz is not None:
        expected_dt = 1.0 / float(args.step_hz)
    else:
        expected_dt = 0.1
        info_path = root / "meta" / "info.json"
        if info_path.exists():
            try:
                info = json.loads(info_path.read_text(encoding="utf-8"))
                fps = float(info.get("fps", 0.0))
                if fps > 0:
                    expected_dt = 1.0 / fps
            except Exception:
                pass

    rgb_cols, dep_cols = detect_image_cols(df)
    all_img_cols = rgb_cols + dep_cols

    # 分组 episode
    eps = sorted(df["episode_index"].astype(int).unique().tolist())
    if args.max_episodes and args.max_episodes > 0:
        eps = eps[: int(args.max_episodes)]

    rows = []
    miss_detail_rows = []

    for ep in eps:
        dfe = df[df["episode_index"].astype(int) == ep].reset_index(drop=True)
        if len(dfe) == 0:
            continue

        # missing
        miss = compute_missing_rate_series(dfe, all_img_cols)
        miss_avg = float(np.mean(list(miss.values()))) if miss else 0.0

        # dt stability
        dt_s = compute_dt_stats(dfe)
        dt_std = float(dt_s.get("std_dt", float("nan")))

        # joint spikes
        spike = compute_joint_speed_spike_rate(dfe, state_dim=14, thresh=args.speed_thresh)
        spike_med = float(spike.get("spike_rate_median", float("nan")))

        # rgb quality: 对所有 rgb_cols 求平均（避免只看 top）
        rgb_black, rgb_repeat, rgb_blur = [], [], []
        for c in rgb_cols:
            q = rgb_quality_one_stream(root, dfe, c, sample_k=args.sample_k)
            rgb_black.append(q["black_rate"])
            rgb_repeat.append(q["repeat_rate"])
            rgb_blur.append(q["blur_p10"])
        rgb_black_avg = float(np.nanmean(rgb_black)) if len(rgb_black) else float("nan")
        rgb_repeat_avg = float(np.nanmean(rgb_repeat)) if len(rgb_repeat) else float("nan")
        rgb_blur_p10_avg = float(np.nanmean(rgb_blur)) if len(rgb_blur) else float("nan")

        # depth quality
        dep_valid, dep_zero = [], []
        for c in dep_cols:
            qd = depth_quality_one_stream(root, dfe, c, sample_k=args.sample_k)
            dep_valid.append(qd["valid_p10"])
            dep_zero.append(qd["zero_p50"])
        dep_valid_p10_avg = float(np.nanmean(dep_valid)) if len(dep_valid) else float("nan")

        # score
        score = score_episode(
            miss_avg=miss_avg,
            std_dt=dt_std,
            expected_dt=expected_dt,
            spike_rate_med=spike_med,
            rgb_black_avg=rgb_black_avg,
            rgb_repeat_avg=rgb_repeat_avg,
            rgb_blur_p10_avg=rgb_blur_p10_avg,
            dep_valid_p10_avg=dep_valid_p10_avg,
        )

        row = {
            "episode_index": int(ep),
            "length": int(len(dfe)),
            "missing_avg": float(miss_avg),
            "dt_std": float(dt_std),
            "spike_rate_med": float(spike_med),
            "rgb_black_avg": float(rgb_black_avg),
            "rgb_repeat_avg": float(rgb_repeat_avg),
            "rgb_blur_p10_avg": float(rgb_blur_p10_avg),
            "dep_valid_p10_avg": float(dep_valid_p10_avg),
            **score,
        }
        rows.append(row)

        miss_detail_rows.append({"episode_index": int(ep), **miss})

    df_sum = pd.DataFrame(rows).sort_values("score_total", ascending=False).reset_index(drop=True)
    df_miss = pd.DataFrame(miss_detail_rows).set_index("episode_index") if len(miss_detail_rows) else pd.DataFrame()

    report_dir = root / "report_quality"
    safe_mkdir(report_dir)

    # 输出 CSV
    df_sum.to_csv(report_dir / "summary.csv", index=False, encoding="utf-8-sig")
    if not df_miss.empty:
        df_miss.to_csv(report_dir / "missing_detail.csv", encoding="utf-8-sig")

    # 图：Top scores、缺帧热力图、Δt std
    plot_episode_scores(df_sum, report_dir / "episode_scores_top.png", topn=min(50, len(df_sum)))
    plot_dt_std(df_sum, report_dir / "dt_std_across_episodes.png")

    if not df_miss.empty:
        miss_cols = df_miss.columns.tolist()
        plot_missing_heatmap(df_sum.merge(df_miss, left_on="episode_index", right_index=True, how="left"),
                             miss_cols=miss_cols,
                             out=report_dir / "missing_heatmap_worst.png",
                             topn=min(30, len(df_sum)))

    # summary.json
    out_json = {
        "root": str(root),
        "episodes": int(len(df_sum)),
        "expected_dt": float(expected_dt),
        "rgb_cols": rgb_cols,
        "depth_cols": dep_cols,
        "top5": df_sum.head(5).to_dict(orient="records"),
        "bottom5": df_sum.tail(5).to_dict(orient="records"),
    }
    (report_dir / "summary.json").write_text(json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[OK] 输出到: {report_dir}")
    print("Top5 episodes by score_total:")
    print(df_sum[["episode_index", "score_total", "missing_avg", "dt_std", "spike_rate_med"]].head(5).to_string(index=False))
    print("Bottom5 episodes by score_total:")
    print(df_sum[["episode_index", "score_total", "missing_avg", "dt_std", "spike_rate_med"]].tail(5).to_string(index=False))


if __name__ == "__main__":
    main()
