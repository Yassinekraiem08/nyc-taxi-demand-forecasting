"""Compare 2023 candidates at the intended training budgets and export recommendations."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .tree_confirm import select_challenger
from .tree_cross import MIX, daily, paired_stats
from .tree_groups import grouped_scores
from .tree_handoff import check_grid, forecast_counts
from .tree_run import digest
from .tree_summary import KEYS, METRICS, audit_fold, sensitivity
from .tree_sweep import candidates
from .tree_traffic import TRAIN_SHA
from .trees import SEED

FOREST = "rf_b_combined_100000"


def summarize(scores):
    reference = scores.loc[scores.parameter == "base"].set_index(["model", "fold"])
    summary = []
    for tag, part in scores.groupby("candidate"):
        part = part.sort_values("fold")
        family = part.model.iloc[0]
        controls = reference.loc[family].sort_index()
        if len(part) != 5 or part.fold.tolist() != controls.index.tolist():
            raise ValueError("Expected a paired run for each month")
        row = {
            "model": family,
            "candidate": tag,
            "n": int(part.n.sum()),
            **part[METRICS].mean().to_dict(),
            "mean_fit_s": part.fit_s.mean(),
        }
        for scale in ["log", "pickups"]:
            metric = "mae_" + scale
            diff = part[metric].to_numpy() - controls[metric].to_numpy()
            row["change_" + scale] = diff.mean()
            row["wins_" + scale] = int((diff < 0).sum())
            row["change_no_september_" + scale] = np.delete(diff, 2).mean()
        summary.append(row)
    return pd.DataFrame(summary).sort_values(["model", "mae_log", "candidate"])


def read_scores(original, sweep, confirm):
    screen = pd.read_csv(sweep / "metrics.csv")
    alt = select_challenger(screen)
    initial = pd.read_csv(original / "by_fold.csv")
    second = pd.read_csv(confirm / "metrics.csv")
    meta = json.loads((confirm / "manifest.json").read_text())
    if (
        meta["screen_sha256"] != digest(sweep / "metrics.csv")
        or meta["candidates"] != {alt: candidates()[alt]}
        or meta["source_sha256"] != TRAIN_SHA
    ):
        raise ValueError("Unexpected full-window challenger")
    base = initial[initial.candidate == MIX].copy()
    base["candidate"] = "xgb_base"
    base["parameter"] = "base"
    base["value"] = np.nan
    if not (
        second.candidate.eq(alt).all()
        and len(second) == 5
        and set(second.fold) == set(base.fold)
        and second.features.eq("yellow_fhvhv").all()
    ):
        raise ValueError("Incomplete full-window comparison")
    for col in ["train_n", "n", "train_end", "validation_start", "validation_end"]:
        if (
            not base.set_index("fold")[col]
            .sort_index()
            .equals(second.set_index("fold")[col].sort_index())
        ):
            raise ValueError(f"Mismatched {col}")
    rf = screen[screen.model == "rf"].copy()
    np.testing.assert_allclose(
        initial.loc[initial.candidate == FOREST].sort_values("fold")[METRICS],
        rf.loc[rf.candidate == "rf_base"].sort_values("fold")[METRICS],
        rtol=1e-9,
    )
    return screen, pd.concat([rf, base, second], ignore_index=True), alt


def report(original, sweep, confirm, out):
    screen, finalists, alt = read_scores(original, sweep, confirm)
    ranked = summarize(finalists)
    wins = ranked.drop_duplicates("model").set_index("model").candidate.to_dict()
    sets = candidates()
    frames = []
    for k in range(1, 6):
        key = f"fold{k}"
        full = pd.read_parquet(original / "full" / (key + ".parquet"))
        sampled = pd.read_parquet(sweep / (key + ".parquet"))
        challenger = pd.read_parquet(confirm / (key + ".parquet"))
        parts = [sampled, challenger, full]
        for frame in parts[1:]:
            pd.testing.assert_frame_equal(sampled[KEYS], frame[KEYS])
        audit_fold(sampled, screen[screen.fold == key], k)
        rows = sampled[KEYS].copy()
        rows["xgb_base"] = full[MIX]
        rows[alt] = challenger[alt]
        for tag in finalists.loc[finalists.model == "rf", "candidate"].unique():
            rows[tag] = sampled[tag]
        audit_fold(rows, finalists[finalists.fold == key], k)
        frames.append(rows)
    rows = pd.concat(frames, ignore_index=True)
    rows["service"] = "yellow"
    rows["forecast_origin"] = rows.hour
    check_grid(rows)
    for model, tag in wins.items():
        rows[model] = rows[tag]
        rows[model + "_pickups"] = np.expm1(rows[model].to_numpy())
    out.mkdir(parents=True, exist_ok=True)
    summarize(screen).to_csv(out / "screen_summary.csv", index=False)
    screen.to_csv(out / "screen_folds.csv", index=False)
    ranked.to_csv(out / "budget_summary.csv", index=False)
    finalists[screen.columns].to_csv(out / "budget_folds.csv", index=False)
    changes = []
    for model, tag in wins.items():
        paired_days = daily(rows, model + "_base", tag)
        for scale in ("log", "pickups"):
            stats = paired_stats(paired_days, scale)
            row = ranked[ranked.candidate == tag].iloc[0]
            np.testing.assert_allclose(stats["both_mae"], row["mae_" + scale])
            np.testing.assert_allclose(
                stats["delta"], row["change_" + scale], atol=1e-10
            )
            changes.append({"model": model, "candidate": tag, **stats})
    pd.DataFrame(changes).rename(
        columns={"own_mae": "base_mae", "both_mae": "selected_mae"}
    ).to_csv(out / "selected_changes.csv", index=False)
    labels = ["seasonal_naive", "historical_mean", *wins.values()]
    grouped_scores(rows, labels).to_csv(out / "selected_subgroups.csv", index=False)
    sensitivity(rows, labels).to_csv(out / "selected_sensitivity.csv", index=False)
    forecast_counts(rows).to_parquet(
        out / "demand_validation.parquet",
        compression="zstd",
        index=False,
        use_dictionary=["service", "zone", "forecast_origin", "hour", "fold"],
        use_byte_stream_split=["rf_pickups", "xgb_pickups"],
    )
    decision = {
        "stage": "2023 validation only",
        "target": "yellow",
        "seed": SEED,
        "train_sha256": TRAIN_SHA,
        "rule": "Lowest equal-month log MAE at the intended training budget",
        "full_comparison": alt,
        "models": {
            m: {
                "candidate": t,
                "train_rows": 100000 if m == "rf" else "full",
                **sets[t],
            }
            for m, t in wins.items()
        },
        "files": {
            p.name: digest(p)
            for p in [
                out / "screen_folds.csv",
                out / "budget_folds.csv",
                out / "demand_validation.parquet",
            ]
        },
    }
    (out / "recommended.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(
        ranked[
            ["candidate", "mae_log", "mae_pickups", "change_log", "wins_log"]
        ].to_string(index=False)
    )
    print("Verified rows:", len(rows), wins)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["original", "sweep", "confirm", "out"]:
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report(args.original, args.sweep, args.confirm, args.out)
