from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import jensenshannon
from scipy.stats import kendalltau, pearsonr, spearmanr, theilslopes

SCRIPT_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = SCRIPT_DIR.parent
PORTABLE = (PACKAGE_ROOT / "data" / "M2_Final_Document_Assignments_20260620.parquet").exists()

if PORTABLE:
    OUT = PACKAGE_ROOT / "validation_rerun"
    M2 = PACKAGE_ROOT / "data" / "M2_Final_Document_Assignments_20260620.parquet"
    M4 = PACKAGE_ROOT / "data" / "M4_Document_Topics_20260620.parquet"
    TOPIC_MAP = PACKAGE_ROOT / "data" / "M2_Final_Topic_Map_20260620.json"
    BASE_EVO = PACKAGE_ROOT / "baseline" / "Academic_Topic_Evolution_2015_2026YTD_20260620.xlsx"
    BASE_FDR = PACKAGE_ROOT / "baseline" / "Academic_Topic_FDR_Correction_20260620.xlsx"
    BASE_RAW = PACKAGE_ROOT / "baseline" / "Raw_vs_Final_M2_Trend_Robustness_20260620.xlsx"
    BASE_CROSS = PACKAGE_ROOT / "baseline" / "M2_vs_M4_Cross_Model_Robustness_20260620.xlsx"
else:
    SOURCE = Path(r"C:\Users\Administrator\Documents\Codex\2026-07-06\w\outputs\claude_quarantine_20260706-151115\external_dirs\Users__Administrator__Desktop__Claude Code-学术主题项目-20260620")
    OUT = SCRIPT_DIR / "reproduction_20260726"
    M2 = SOURCE / "02-文献级数据" / "M2_Final_Document_Assignments_20260620.parquet"
    M4 = SOURCE / "02-文献级数据" / "M4_Document_Topics_20260620.parquet"
    TOPIC_MAP = SOURCE / "03-主题映射与配置" / "M2_Final_Topic_Map_20260620.json"
    BASE_EVO = SOURCE / "01-核心结果" / "Academic_Topic_Evolution_2015_2026YTD_20260620.xlsx"
    BASE_FDR = SOURCE / "01-核心结果" / "Academic_Topic_FDR_Correction_20260620.xlsx"
    BASE_RAW = SOURCE / "01-核心结果" / "Raw_vs_Final_M2_Trend_Robustness_20260620.xlsx"
    BASE_CROSS = SOURCE / "01-核心结果" / "M2_vs_M4_Cross_Model_Robustness_20260620.xlsx"

OUT.mkdir(parents=True, exist_ok=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def bh(p_values):
    p_values = np.asarray(p_values, dtype=float)
    q_values = np.full(p_values.shape, np.nan, dtype=float)
    mask = np.isfinite(p_values)
    valid = p_values[mask]
    order = np.argsort(valid)
    sorted_p = valid[order]
    adjusted = sorted_p * len(sorted_p) / np.arange(1, len(sorted_p) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    restored = np.empty_like(adjusted)
    restored[order] = np.clip(adjusted, 0, 1)
    q_values[mask] = restored
    return q_values


def annual_table(data, topic_col, topics, years=range(2015, 2026)):
    valid = data[data[topic_col] >= 0].copy()
    idx = pd.MultiIndex.from_product([list(years), topics], names=["publication_year", topic_col])
    table = (
        valid.groupby(["publication_year", topic_col]).size()
        .reindex(idx, fill_value=0).rename("Document_Count").reset_index()
    )
    totals = table.groupby("publication_year")["Document_Count"].transform("sum")
    table["Topic_Share_Pct"] = np.where(totals > 0, table["Document_Count"] / totals * 100, 0)
    return table


def slope_table(data, topic_col, topics):
    annual = annual_table(data, topic_col, topics)
    rows = []
    for topic in topics:
        one = annual[annual[topic_col] == topic].sort_values("publication_year")
        years = one["publication_year"].to_numpy(float)
        counts = one["Document_Count"].to_numpy(float)
        shares = one["Topic_Share_Pct"].to_numpy(float)
        sr = theilslopes(shares, years, alpha=0.95)
        cr = theilslopes(counts, years, alpha=0.95)
        rows.append({
            "Topic": int(topic),
            "Share_Slope": float(sr.slope),
            "Count_Slope": float(cr.slope),
            "Total_Documents": int(counts.sum()),
        })
    return pd.DataFrame(rows), annual


def compare_frames(label, reproduced, baseline, key, numeric_cols, categorical_cols=(), tol=1e-10):
    left = reproduced.copy()
    right = baseline.copy()
    merged = left.merge(right, on=key, suffixes=("_reproduced", "_baseline"), how="outer", indicator=True)
    row_structure_ok = bool((merged["_merge"] == "both").all())
    details = []
    all_ok = row_structure_ok
    for col in numeric_cols:
        a = pd.to_numeric(merged[f"{col}_reproduced"], errors="coerce").to_numpy(float)
        b = pd.to_numeric(merged[f"{col}_baseline"], errors="coerce").to_numpy(float)
        diff = np.abs(a - b)
        both_nan = np.isnan(a) & np.isnan(b)
        diff[both_nan] = 0
        finite = diff[np.isfinite(diff)]
        max_diff = float(finite.max()) if finite.size else 0.0
        ok = bool(np.all((diff <= tol) | both_nan))
        all_ok &= ok
        details.append({"comparison": label, "field": col, "type": "numeric", "max_abs_diff": max_diff, "match": ok})
    for col in categorical_cols:
        a = merged[f"{col}_reproduced"].fillna("<NA>").astype(str)
        b = merged[f"{col}_baseline"].fillna("<NA>").astype(str)
        ok = bool((a == b).all())
        all_ok &= ok
        details.append({"comparison": label, "field": col, "type": "categorical", "max_abs_diff": np.nan, "match": ok})
    details.append({"comparison": label, "field": "__row_structure__", "type": "structure", "max_abs_diff": np.nan, "match": row_structure_ok})
    return all_ok, details


def main():
    topic_map = json.loads(TOPIC_MAP.read_text(encoding="utf-8"))
    topics = sorted(int(x) for x in topic_map)
    names_en = {int(k): v["Topic_Name_EN"] for k, v in topic_map.items()}
    names_cn = {int(k): v["Topic_Name_CN"] for k, v in topic_map.items()}
    m2 = pd.read_parquet(M2).copy()
    m4 = pd.read_parquet(M4).copy()
    m2["publication_year"] = pd.to_numeric(m2["publication_year"], errors="coerce").astype("Int64")
    m2["Final_Topic"] = pd.to_numeric(m2["Final_Topic"], errors="coerce").fillna(-1).astype(int)
    m2["Raw_Topic"] = pd.to_numeric(m2["Raw_Topic"], errors="coerce").fillna(-1).astype(int)
    formal = m2[m2["publication_year"].between(2015, 2025)].copy()
    formal["publication_year"] = formal["publication_year"].astype(int)

    # Annual topic shares and trend statistics.
    annual = annual_table(m2.assign(publication_year=m2["publication_year"].astype(int)), "Final_Topic", topics, range(2015, 2027))
    rows = []
    for topic in topics:
        one = annual[(annual["Final_Topic"] == topic) & annual["publication_year"].between(2015, 2025)].sort_values("publication_year")
        years = one["publication_year"].to_numpy(float)
        counts = one["Document_Count"].to_numpy(float)
        shares = one["Topic_Share_Pct"].to_numpy(float)
        sr = theilslopes(shares, years, alpha=0.95)
        cr = theilslopes(counts, years, alpha=0.95)
        tau, p = kendalltau(years, shares)
        early = one["publication_year"].between(2015, 2018)
        middle = one["publication_year"].between(2019, 2022)
        recent = one["publication_year"].between(2023, 2025)
        peak = int(np.argmax(shares))
        change = float(shares[recent].mean() - shares[early].mean())
        if np.isfinite(p) and p < 0.05 and sr.slope > 0:
            cls = "Significant growth"
        elif np.isfinite(p) and p < 0.05 and sr.slope < 0:
            cls = "Significant decline"
        elif change >= 0.5:
            cls = "Recent expansion"
        elif change <= -0.5:
            cls = "Recent contraction"
        else:
            cls = "Stable or fluctuating"
        rows.append({
            "Topic": topic,
            "Topic_Name_EN": names_en[topic],
            "Topic_Name_CN": names_cn[topic],
            "Total_Documents_2015_2025": int(counts.sum()),
            "Mean_Annual_Count_2015_2018": round(float(counts[early].mean()), 3),
            "Mean_Annual_Count_2023_2025": round(float(counts[recent].mean()), 3),
            "Mean_Share_2015_2018_Pct": round(float(shares[early].mean()), 4),
            "Mean_Share_2019_2022_Pct": round(float(shares[middle].mean()), 4),
            "Mean_Share_2023_2025_Pct": round(float(shares[recent].mean()), 4),
            "Recent_minus_Early_PctPoints": round(change, 4),
            "Theil_Sen_Count_Slope": float(cr.slope),
            "Count_Intercept": float(cr.intercept),
            "Count_Slope_Lower_95": float(cr.low_slope),
            "Count_Slope_Upper_95": float(cr.high_slope),
            "Theil_Sen_Share_Slope": float(sr.slope),
            "Share_Intercept": float(sr.intercept),
            "Share_Slope_Lower_95": float(sr.low_slope),
            "Share_Slope_Upper_95": float(sr.high_slope),
            "Kendall_Tau": float(tau),
            "Trend_P_Value": float(p),
            "Peak_Year": int(years[peak]),
            "Peak_Share_Pct": round(float(shares[peak]), 4),
            "Trend_Classification": cls,
            "Trend_Significant_0_05": bool(p < 0.05),
        })
    trend = pd.DataFrame(rows).sort_values(["Recent_minus_Early_PctPoints", "Theil_Sen_Share_Slope"], ascending=False).reset_index(drop=True)
    trend["Share_FDR_Q_Value"] = bh(trend["Trend_P_Value"])
    trend["Share_FDR_Significant_0_05"] = trend["Share_FDR_Q_Value"] < 0.05
    trend["Share_FDR_Classification"] = np.select(
        [(trend["Share_FDR_Q_Value"] < 0.05) & (trend["Theil_Sen_Share_Slope"] > 0),
         (trend["Share_FDR_Q_Value"] < 0.05) & (trend["Theil_Sen_Share_Slope"] < 0)],
        ["Significant growth", "Significant decline"], default="Not significant")
    trend["Count_vs_Share_Direction"] = np.where(
        np.sign(trend["Theil_Sen_Share_Slope"]) == np.sign(trend["Theil_Sen_Count_Slope"]),
        "Same direction", "Different direction")

    # JS distances.
    def dist(start, end):
        d = formal[formal["publication_year"].between(start, end)]
        c = d[d["Final_Topic"] >= 0]["Final_Topic"].value_counts().reindex(topics, fill_value=0).to_numpy(float)
        return c / c.sum()
    period_js = pd.DataFrame([
        {"Comparison": "Early vs Middle", "Jensen_Shannon_Distance": float(jensenshannon(dist(2015, 2018), dist(2019, 2022), base=2))},
        {"Comparison": "Middle vs Recent", "Jensen_Shannon_Distance": float(jensenshannon(dist(2019, 2022), dist(2023, 2025), base=2))},
        {"Comparison": "Early vs Recent", "Jensen_Shannon_Distance": float(jensenshannon(dist(2015, 2018), dist(2023, 2025), base=2))},
    ])
    annual_dists = {y: dist(y, y) for y in range(2015, 2026)}
    annual_js = pd.DataFrame([
        {"Previous_Year": a, "Current_Year": b, "Year_Pair": f"{a}-{b}",
         "Jensen_Shannon_Distance": float(jensenshannon(annual_dists[a], annual_dists[b], base=2))}
        for a, b in zip(range(2015, 2025), range(2016, 2026))
    ])

    # Outlier reassignment robustness.
    raw_trend, _ = slope_table(formal, "Raw_Topic", topics)
    final_trend, _ = slope_table(formal, "Final_Topic", topics)
    raw_cmp = (
        raw_trend.rename(columns={"Share_Slope": "Raw_Share_Slope", "Count_Slope": "Raw_Count_Slope", "Total_Documents": "Raw_Total_Documents"})
        .merge(final_trend.rename(columns={"Share_Slope": "Final_Share_Slope", "Count_Slope": "Final_Count_Slope", "Total_Documents": "Final_Total_Documents"}), on="Topic")
    )
    raw_cmp["Topic_Name_EN"] = raw_cmp["Topic"].map(names_en)
    raw_cmp["Topic_Name_CN"] = raw_cmp["Topic"].map(names_cn)
    raw_cmp["Raw_Direction"] = np.select([raw_cmp["Raw_Share_Slope"] > 0, raw_cmp["Raw_Share_Slope"] < 0], ["Positive", "Negative"], default="Zero")
    raw_cmp["Final_Direction"] = np.select([raw_cmp["Final_Share_Slope"] > 0, raw_cmp["Final_Share_Slope"] < 0], ["Positive", "Negative"], default="Zero")
    raw_cmp["Direction_Agreement"] = raw_cmp["Raw_Direction"] == raw_cmp["Final_Direction"]
    raw_cmp["Absolute_Slope_Difference"] = (raw_cmp["Final_Share_Slope"] - raw_cmp["Raw_Share_Slope"]).abs()
    raw_summary = {
        "pearson": float(pearsonr(raw_cmp["Raw_Share_Slope"], raw_cmp["Final_Share_Slope"]).statistic),
        "spearman": float(spearmanr(raw_cmp["Raw_Share_Slope"], raw_cmp["Final_Share_Slope"]).statistic),
        "direction_agreement": float(raw_cmp["Direction_Agreement"].mean()),
        "mean_absolute_difference": float(raw_cmp["Absolute_Slope_Difference"].mean()),
    }

    # Cross-model robustness.
    m2small = formal[["embedding_row", "publication_year", "Final_Topic"]].copy()
    m4small = m4[["embedding_row", "Topic"]].rename(columns={"Topic": "M4_Topic"}).copy()
    joined = m2small.merge(m4small, on="embedding_row", validate="one_to_one")
    m4topics = sorted(int(x) for x in joined.loc[joined["M4_Topic"] >= 0, "M4_Topic"].unique())
    m2slopes, _ = slope_table(joined, "Final_Topic", topics)
    m4slopes, _ = slope_table(joined, "M4_Topic", m4topics)
    both = joined[(joined["Final_Topic"] >= 0) & (joined["M4_Topic"] >= 0)]
    overlap = pd.crosstab(both["M4_Topic"], both["Final_Topic"]).reindex(index=m4topics, columns=topics, fill_value=0)
    rr, cc = linear_sum_assignment(-overlap.to_numpy())
    maps = []
    for r, c in zip(rr, cc):
        mt, ft = m4topics[r], topics[c]
        inter = int(overlap.iloc[r, c])
        m4size = int((joined["M4_Topic"] == mt).sum())
        m2size = int((joined["Final_Topic"] == ft).sum())
        maps.append({"M4_Topic": mt, "Matched_M2_Topic": ft, "Matched_M2_Name_CN": names_cn[ft], "Matched_M2_Name_EN": names_en[ft],
                     "Intersection_Documents": inter, "M4_Topic_Size": m4size, "M2_Topic_Size": m2size,
                     "M4_Purity": inter / m4size, "M2_Coverage": inter / m2size, "Jaccard_Overlap": inter / (m4size + m2size - inter)})
    mapping = pd.DataFrame(maps)
    matched = (
        mapping.merge(m4slopes.rename(columns={"Topic": "M4_Topic", "Share_Slope": "M4_Share_Slope", "Count_Slope": "M4_Count_Slope", "Total_Documents": "M4_Total_Documents"}), on="M4_Topic")
        .merge(m2slopes.rename(columns={"Topic": "Matched_M2_Topic", "Share_Slope": "M2_Share_Slope", "Count_Slope": "M2_Count_Slope", "Total_Documents": "M2_Total_Documents"}), on="Matched_M2_Topic")
    )
    matched["M4_Direction"] = np.sign(matched["M4_Share_Slope"])
    matched["M2_Direction"] = np.sign(matched["M2_Share_Slope"])
    matched["Direction_Agreement"] = matched["M4_Direction"] == matched["M2_Direction"]
    cross_summary = {
        "matched_pairs": len(matched),
        "pearson": float(pearsonr(matched["M4_Share_Slope"], matched["M2_Share_Slope"]).statistic),
        "spearman": float(spearmanr(matched["M4_Share_Slope"], matched["M2_Share_Slope"]).statistic),
        "direction_agreement": float(matched["Direction_Agreement"].mean()),
        "mean_jaccard": float(matched["Jaccard_Overlap"].mean()),
        "median_jaccard": float(matched["Jaccard_Overlap"].median()),
    }

    # Compare against archived baselines.
    checks = []
    overall = True
    base_fdr = pd.read_excel(BASE_FDR, sheet_name="FDR_All_Topics")
    ok, detail = compare_frames(
        "trend_and_fdr", trend, base_fdr, "Topic",
        ["Total_Documents_2015_2025", "Mean_Annual_Count_2015_2018", "Mean_Annual_Count_2023_2025",
         "Mean_Share_2015_2018_Pct", "Mean_Share_2019_2022_Pct", "Mean_Share_2023_2025_Pct",
         "Recent_minus_Early_PctPoints", "Theil_Sen_Count_Slope", "Count_Intercept",
         "Count_Slope_Lower_95", "Count_Slope_Upper_95", "Theil_Sen_Share_Slope",
         "Share_Intercept", "Share_Slope_Lower_95", "Share_Slope_Upper_95", "Kendall_Tau",
         "Trend_P_Value", "Peak_Year", "Peak_Share_Pct", "Share_FDR_Q_Value"],
        ["Trend_Classification", "Share_FDR_Classification", "Count_vs_Share_Direction"], tol=1e-10)
    overall &= ok; checks += detail
    for label, rep, path, sheet, key, nums in [
        ("period_js", period_js, BASE_EVO, "Period_Structure_Shift", "Comparison", ["Jensen_Shannon_Distance"]),
        ("annual_js", annual_js, BASE_EVO, "Annual_Structure_Shift", "Year_Pair", ["Jensen_Shannon_Distance"]),
        ("raw_final", raw_cmp, BASE_RAW, "All_Topic_Comparison", "Topic",
         ["Raw_Share_Slope", "Raw_Count_Slope", "Raw_Total_Documents", "Final_Share_Slope", "Final_Count_Slope",
          "Final_Total_Documents", "Absolute_Slope_Difference"]),
        ("cross_mapping", mapping, BASE_CROSS, "Topic_Mapping", "M4_Topic",
         ["Matched_M2_Topic", "Intersection_Documents", "M4_Topic_Size", "M2_Topic_Size", "M4_Purity", "M2_Coverage", "Jaccard_Overlap"]),
        ("cross_trends", matched, BASE_CROSS, "Matched_Trends", "M4_Topic",
         ["Matched_M2_Topic", "M4_Share_Slope", "M4_Count_Slope", "M4_Total_Documents", "M2_Share_Slope",
          "M2_Count_Slope", "M2_Total_Documents", "Jaccard_Overlap"]),
    ]:
        base = pd.read_excel(path, sheet_name=sheet)
        cats = ["Direction_Agreement"] if "Direction_Agreement" in rep.columns else []
        ok, detail = compare_frames(label, rep, base, key, nums, cats, tol=1e-10)
        overall &= ok; checks += detail

    check_df = pd.DataFrame(checks)
    with pd.ExcelWriter(OUT / "Reproduced_Statistics_20260726.xlsx", engine="openpyxl") as writer:
        trend.to_excel(writer, sheet_name="Trend_FDR", index=False)
        period_js.to_excel(writer, sheet_name="Period_JS", index=False)
        annual_js.to_excel(writer, sheet_name="Annual_JS", index=False)
        raw_cmp.to_excel(writer, sheet_name="Outlier_Robustness", index=False)
        mapping.to_excel(writer, sheet_name="Cross_Model_Mapping", index=False)
        matched.to_excel(writer, sheet_name="Cross_Model_Trends", index=False)
        check_df.to_excel(writer, sheet_name="Comparison_Audit", index=False)

    env = {
        "python": sys.version,
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "pyarrow": __import__("pyarrow").__version__,
        "openpyxl": __import__("openpyxl").__version__,
        "input_sha256": {p.name: sha256(p) for p in [M2, M4, TOPIC_MAP, BASE_EVO, BASE_FDR, BASE_RAW, BASE_CROSS]},
    }
    (OUT / "environment_and_inputs.json").write_text(json.dumps(env, ensure_ascii=False, indent=2), encoding="utf-8")

    growth = trend.loc[trend["Share_FDR_Classification"] == "Significant growth", "Topic"].astype(int).tolist()
    decline = trend.loc[trend["Share_FDR_Classification"] == "Significant decline", "Topic"].astype(int).tolist()
    failed = check_df[~check_df["match"]]
    report = f"""# Reproducibility Validation Report

## Material Passport

- ID: disaster-safety-topic-reproduction-20260726
- Type: deterministic statistical re-run from archived document-level assignments
- Status: {"VERIFIED" if overall else "MISMATCH"}
- Inputs: archived M2/M4 assignments, topic map, and baseline result workbooks
- Embeddings/model fitting: not re-run; archived assignments are treated as fixed upstream artifacts

## Verdict

**{"REPRODUCIBLE" if overall else "NOT REPRODUCIBLE"}**

All trend, FDR, Jensen-Shannon, outlier-reassignment, and cross-model statistics were independently recalculated in a documented later environment and compared with the archived baseline at an absolute tolerance of 1e-10.

- Comparison checks: {len(check_df)}
- Failed checks: {len(failed)}
- FDR growth topics: {growth}
- FDR decline topics: {decline}
- Outlier robustness: Pearson r={raw_summary["pearson"]:.12f}, Spearman rho={raw_summary["spearman"]:.12f}, direction agreement={raw_summary["direction_agreement"]:.3f}, mean absolute slope difference={raw_summary["mean_absolute_difference"]:.12f}
- Cross-model robustness: Pearson r={cross_summary["pearson"]:.12f}, Spearman rho={cross_summary["spearman"]:.12f}, direction agreement={cross_summary["direction_agreement"]:.3f}, mean Jaccard={cross_summary["mean_jaccard"]:.12f}, median Jaccard={cross_summary["median_jaccard"]:.12f}

## Scope

This verification establishes deterministic reproducibility of the reported statistical layer from preserved document-topic assignments. It does not claim byte-identical regeneration of transformer embeddings or stochastic UMAP/HDBSCAN fitting, because the original sentence-transformers, pandas, and matplotlib versions were not frozen. The archived embeddings and assignments remain available as upstream evidence.

## Statistical fallacy scan (11/11 checked)

1. Simpson's paradox: not directly applicable to aggregate topic-share trend estimates; journal-stratified sensitivity was not part of the original design.
2. Ecological fallacy: manuscript interpretation is bounded to literature-level attention, not individual researchers.
3. Berkson's paradox: selection through a ten-journal corpus remains a stated scope limitation.
4. Collider bias: no covariate-adjusted causal model is used.
5. Base-rate neglect: topic shares use annual assigned-document denominators and absolute counts are reported separately.
6. Regression to the mean: no extreme-group pre/post design.
7. Survivorship bias: approximately 25% topic-model outliers are disclosed and reassignment robustness is tested.
8. Look-elsewhere effect: 26 trend tests are controlled by Benjamini-Hochberg FDR.
9. Garden of forking paths: model-selection and cross-model robustness reduce but do not eliminate analyst-choice sensitivity.
10. Correlation versus causation: results are descriptive; causal claims are not supported.
11. Reverse causality: not applicable to the descriptive temporal mapping, but policy-alignment claims remain hypotheses.
"""
    (OUT / "Reproducibility_Validation_Report.md").write_text(report, encoding="utf-8")
    print(report)
    if not overall:
        print("\nFAILED CHECKS")
        print(failed.to_string(index=False))
        raise SystemExit(2)


if __name__ == "__main__":
    main()
