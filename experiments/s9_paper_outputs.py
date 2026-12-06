#!/usr/bin/env python
"""Step 9 -- every table and figure of the paper, built from the step outputs.

Uses only results/ (no dataset, no model, no LLM call). Tables are written as CSV and LaTeX (booktabs)
to results/paper/tables/, figures as PNG (300 dpi) to results/paper/figures/. Values quoted in the
text that are not in a table (statistical tests, gate rejection rates, etc.) are written to
results/paper/text_statistics.json. An index of all outputs is written to results/paper/README.md.

  Tables                                                    inputs
    class_distribution_<dataset>   training-split classes    s0
    datasets_and_data_quality      splits, features, checks  s0
    encoder_diagnostics            five seeds                s2
    selected_thresholds            validation selection      s3
    overall_performance            test results, 95 % CIs    s3
    exact_copies_vs_novel_flows    copied vs novel flows     s1 records + s3
    routing_across_layers          share of flows per layer  s3 + s4
    ablation                       component ablation        s3
    baseline_comparison            RF, XGBoost, MLP          s5 + s3
    latency_and_cost               live latency              s4 + s5
    faiss_index_cost               FAISS indices             s6
    ragas_evaluation               explanation quality       s7 + s3
    explanation_cases              cases A-E                 s1 + s3 + s7
    escalated_flows_by_confidence  adjusted LLM confidence   s1 + s3
  Figures
    threshold_sensitivity, fpr_fnr_vs_gamma_bin, per_class_recall, confusion_matrices_*,
    confidence_correct_vs_incorrect, latency_cdf, faiss_recall_vs_latency,
    faiss_latency_vs_memory_size, ragas_scores, explanation_case_A

    python experiments/s9_paper_outputs.py
"""
from __future__ import annotations

import json
import re
import shutil

import numpy as np
import pandas as pd
import yaml

from common import CONFIG_DIR, DATASETS, NAMES, RESULTS, load_llm_records, log, read_jsonl, records_path, run_main
from contrastiot.pipeline import calibrate

OUT = RESULTS / "paper"
TAB, FIG = OUT / "tables", OUT / "figures"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e2e1dd"
COL = {"cicids2017": "#2a78d6", "rtiot2022": "#eb6834", "wustl_ehms2020": "#1baf7a"}
ORDER = ["cicids2017", "rtiot2022", "wustl_ehms2020"]                 # order used in the paper
INDEX, STATS = [], {}

# Display names used in the paper (dataset label strings are kept in all CSV outputs)
DISPLAY = {"ARP_poisioning": "ARP_Poisoning", "normal": "Normal", "Infiltration - Portscan": "Infiltration-Portscan",
           "Web Attack - Brute Force": "Web Attack-Brute Force", "Web Attack - XSS": "Web Attack-XSS",
           "Web Attack - SQL Injection": "Web Attack-SQL Injection"}
SHORT = {"Web Attack - Brute Force": "Web Atk. Brute Force", "Web Attack - XSS": "Web Atk. XSS",
         "Web Attack - SQL Injection": "Web Atk. SQL Injection", "Metasploit_Brute_Force_SSH": "Metasploit_BF_SSH"}
CASES = [("A", "cicids2017", 399579), ("B", "rtiot2022", 925), ("C", "wustl_ehms2020", 610),
         ("D", "cicids2017", 92295), ("E", "rtiot2022", 492)]


def disp(c, short=False):
    return (SHORT.get(c) if short and c in SHORT else None) or DISPLAY.get(c, c)


# ============================================================================== inputs
def benign(ds):
    return yaml.safe_load(open(CONFIG_DIR / f"{ds}.yaml"))["data"]["benign_label"]


def summary(ds):
    return json.loads((RESULTS / "s3_cascade" / f"summary_{ds}.json").read_text())


def test_results(ds):
    return pd.read_csv(RESULTS / "s3_cascade" / f"test_results_{ds}.csv")


def predictions(ds, th="validation-selected"):
    return pd.read_csv(RESULTS / "s3_cascade" / f"test_predictions_{ds}_{th}.csv", dtype={"true_label": str, "pred": str})


def escalated(ds):
    """Test flows that reach Layer 2 (validation-selected thresholds), joined with records and answers."""
    recs = {r["index"]: r for r in load_llm_records(ds, "test")}
    p = predictions(ds)
    p = p[p.layer != "L1"].copy()
    rows = []
    for _, q in p.iterrows():
        r = recs[q["index"]]
        lab = r.get("llm_label")
        c = calibrate(r["llm_raw_conf"], lab, r["a_counts"]) if lab and r["a_counts"].get(lab, 0) > 0 else 0.0
        rows.append({"index": q["index"], "true_label": q.true_label, "pred": q.pred, "layer": q.layer,
                     "llm_label": lab, "llm_raw_conf": r["llm_raw_conf"], "c_llm": c, "knn": r["knn"],
                     "knn_conf": r["knn_conf"], "a_counts": r["a_counts"], "a_groups": r["a_groups"],
                     "reasoning": r.get("llm_reasoning", ""), "llm_correct": lab == q.true_label,
                     "is_benign": q.true_label == benign(ds)})
    return pd.DataFrame(rows)


def ragas(ds):
    pf = pd.read_csv(RESULTS / "s7_ragas" / "ragas_per_flow.csv", dtype={"true_label": str, "llm_label": str})
    pf = pf[pf.dataset == ds]
    lay = predictions(ds).set_index("index")["layer"]
    pf = pf.assign(layer=pf["index"].map(lay))
    return pf


# ============================================================================== writers
def latex(df: pd.DataFrame, name: str, caption: str, label: str):
    def esc(x):
        x = "--" if str(x) in ("nan", "None", "–") else str(x)
        for a, b in (("%", r"\%"), ("&", r"\&"), ("_", r"\_"), ("±", r"$\pm$"), ("γ", r"$\gamma$"), ("≥", r"$\geq$"),
                     ("<", r"$<$"), ("→", r"$\rightarrow$"), ("–", "--")):
            x = x.replace(a, b)
        return x
    cols = list(df.columns)
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{esc(caption)}}}", rf"\label{{{label}}}",
             r"\resizebox{\linewidth}{!}{%", rf"\begin{{tabular}}{{{'l' + 'r' * (len(cols) - 1)}}}", r"\toprule",
             " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    lines += [" & ".join(esc(v) for v in row) + r" \\" for row in df.astype(str).values]
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")
    df.to_csv(TAB / f"{name}.csv", index=False)
    INDEX.append(f"| `tables/{name}.csv` / `.tex` | {caption} |")


def plt_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "font.family": "DejaVu Sans"})
    return plt


def style(ax, title=None, xl=None, yl=None):
    if title:
        ax.set_title(title, fontsize=9, color=INK, loc="left", fontweight="bold")
    if xl:
        ax.set_xlabel(xl)
    if yl:
        ax.set_ylabel(yl)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def save(fig, name, what):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png",):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight", dpi=300)
    import matplotlib.pyplot as plt
    plt.close(fig)
    INDEX.append(f"| `figures/{name}.png` | {what} |")


def pct(x, d=2):
    return "–" if pd.isna(x) else f"{100 * x:.{d}f}"


def pm(m, s, d=2, scale=100):
    return "–" if pd.isna(m) else f"{scale * m:.{d}f} ± {scale * (0 if pd.isna(s) else s):.{d}f}"


# ============================================================================== tables
def tab_datasets():
    a = pd.read_csv(RESULTS / "s0_data_audit" / "data_audit.csv").set_index("dataset")
    for ds in ORDER:
        c = pd.Series(json.loads(a.loc[ds, "classes_train"])).sort_values(ascending=False)
        df = pd.DataFrame({"Class": [disp(k) for k in c.index], "Training flows": [f"{v:,}" for v in c.values],
                           "Proportion (%)": [f"{100 * v / c.sum():.2f}" for v in c.values]})
        df.loc[len(df)] = ["Total", f"{c.sum():,}", "100.00"]
        latex(df, f"class_distribution_{ds}",
              f"{NAMES[ds]} class distribution of the training split (after the validation hold-out).", f"tab:dist_{ds}")
    rows = {}
    for ds in ORDER:
        r = a.loc[ds]
        rows[NAMES[ds]] = {
            "Classes": len(json.loads(r.classes_train)), "Training flows": f"{r.train_flows:,}",
            "Validation flows": f"{r.val_flows:,}", "Test flows": f"{r.test_flows:,}", "Input features d": int(r.d_inputs),
            "log-scaled / linear": f"{int(r.n_log)} / {len(json.loads(r.linear_no_log))}",
            "Constant features removed": len(json.loads(r.constant_removed)),
            "Duplicate training flows (%)": f"{r.duplicate_train_flows_pct:.1f}",
            "Label-conflicting vectors": int(r.conflicting_label_vectors),
            "Test flows with a training copy (%)": f"{r.test_with_training_copy_pct:.1f}"}
    df = pd.DataFrame(rows).reset_index().rename(columns={"index": ""})
    latex(df, "datasets_and_data_quality", "Splits, input features, and data-quality checks of the three datasets.", "tab:datasets")


def tab_encoder():
    e = pd.read_csv(RESULTS / "s2_representation" / "encoder_diagnostics_mean_std.csv").set_index("dataset")
    df = pd.DataFrame([{"Dataset": NAMES[ds], "Initial NT-Xent loss": pm(e.loc[ds, "loss_first_mean"], e.loc[ds, "loss_first_std"], 3, 1),
                        "Final NT-Xent loss": pm(e.loc[ds, "loss_last_mean"], e.loc[ds, "loss_last_std"], 3, 1),
                        "Effective rank": pm(e.loc[ds, "eff_rank_mean"], e.loc[ds, "eff_rank_std"], 1, 1),
                        "Distinct embeddings (%)": f"{e.loc[ds, 'distinct_embeddings_pct_mean']:.2f}"} for ds in ORDER])
    latex(df, "encoder_diagnostics", "Encoder diagnostics across five random seeds (mean ± standard deviation).",
          "tab:encoder")


def tab_thresholds():
    rows = []
    for ds in ORDER:
        s, t = summary(ds), test_results(ds)
        sel = s["selected"]
        v = pd.read_csv(RESULTS / "s3_cascade" / f"sweep_val_{ds}.csv")
        vrow = v[(v.varied == "binary") & np.isclose(v.value, sel["binary"])].iloc[0]
        f = t[t.configuration == "full"].set_index("thresholds")
        rows.append({"Dataset": NAMES[ds], "γ_bin": f"{sel['binary']:.2f}", "γ_llm": f"{sel['llm']:.2f}",
                     "γ_knn": f"{sel['knn']:.2f}", "Validation macro-F1 (%)": pct(vrow.macro_f1),
                     "Test macro-F1 (%) selected": pct(f.loc["validation-selected", "macro_f1"]),
                     "Test macro-F1 (%) default": pct(f.loc["default", "macro_f1"])})
    latex(pd.DataFrame(rows), "selected_thresholds",
          "Thresholds selected on the 1,000-flow validation subsets and the resulting test macro-F1.", "tab:thresholds")


def tab_overall():
    from sklearn.metrics import precision_recall_fscore_support
    rows = []
    for ds in ORDER:
        t = test_results(ds)
        t = t[t.configuration == "full"].set_index("thresholds")
        sel = summary(ds)["selected"]
        variants = [("validation-selected", "")]
        if sel != summary(ds)["default"]:
            variants = [("validation-selected", f" (selected: γ_bin = {sel['binary']:.2f})"),
                        ("default", f" (default: γ_bin = {summary(ds)['default']['binary']:.2f})")]
        for th, suffix in variants:
            r, p = t.loc[th], predictions(ds, th)
            pw, rw, fw, _ = precision_recall_fscore_support(p.true_label, p.pred, average="weighted", zero_division=0)
            rows.append({"Dataset": NAMES[ds] + suffix,
                         "Accuracy": f"{pct(r.accuracy)} [{pct(r.accuracy_ci_lo)}, {pct(r.accuracy_ci_hi)}]",
                         "Precision": pct(pw), "Recall": pct(rw), "Weighted F1": pct(fw),
                         "Macro-F1": f"{pct(r.macro_f1)} [{pct(r.macro_f1_ci_lo)}, {pct(r.macro_f1_ci_hi)}]",
                         "FPR": pct(r.fpr), "FNR": pct(r.fnr), "Min. Recall": pct(r.minority_recall),
                         "Flagged": pct(r.flag_rate)})
    latex(pd.DataFrame(rows), "overall_performance",
          "Overall detection performance of ContrastIoT on the 2,000-flow test subsets (seed 42), in %; "
          "brackets: 95 % bootstrap confidence intervals.", "tab:overall")


def macro_f1(y, p, labels=None):
    from sklearn.metrics import f1_score
    return f1_score(y, p, labels=labels, average="macro", zero_division=0)


def tab_copies():
    rows = []
    for ds in ORDER:
        p = predictions(ds)
        rec = {r["index"]: r for r in read_jsonl(records_path(ds, 42, "test", "llm"))}
        p["novel"] = p["index"].map(lambda i: rec[i]["novel"])
        p["b_d1"] = p["index"].map(lambda i: rec[i]["b_d1"])
        ok = p.true_label == p.pred
        cp, nv = p[~p.novel], p[p.novel]
        rows.append({"Dataset": NAMES[ds], "All n": len(p), "All Acc.": pct(ok.mean()),
                     "All Macro-F1": pct(macro_f1(p.true_label, p.pred, sorted(set(p.true_label)))),
                     "Copy n": len(cp), "Copy Acc.": pct(ok[~p.novel].mean()) if len(cp) else "–",
                     "Novel n": len(nv), "Novel Acc.": pct(ok[p.novel].mean()),
                     "Novel Macro-F1": pct(macro_f1(nv.true_label, nv.pred, sorted(set(nv.true_label))))})
        STATS.setdefault("exact_copies", {})[ds] = {
            "copied_flows_by_class": cp.true_label.value_counts().to_dict(),
            "copied_flow_errors": int((cp.true_label != cp.pred).sum()),
            "copied_flow_errors_by_pair": (cp[cp.true_label != cp.pred].groupby(["true_label", "pred"]).size()
                                           .rename("n").reset_index().to_dict("records")),
            "novel_with_stored_neighbour_within_1e-4_pct": round(100 * float((nv.b_d1 < 1e-4).mean()), 2)}
    latex(pd.DataFrame(rows), "exact_copies_vs_novel_flows",
          "Accuracy and macro-F1 (%) on the 2,000-flow test subsets, split into flows with an exact copy in the "
          "training split and novel flows (seed 42, validation-selected thresholds).", "tab:copies")


def tab_routing():
    rows = {}
    for ds in ORDER:
        r = test_results(ds)
        r = r[(r.configuration == "full") & (r.thresholds == "validation-selected")].iloc[0]
        p = predictions(ds)
        l3 = p[p.layer == "L3"]
        lat = pd.read_csv(RESULTS / "s4_latency" / f"latency_per_flow_{ds}.csv")
        rnd = lat.layer.value_counts(normalize=True) * 100
        rows[("Test subsets", NAMES[ds])] = [r.pct_L1, r.pct_L2, r.pct_L3, 100 * (~l3.flagged).sum() / len(p),
                                             100 * l3.flagged.sum() / len(p), r.pct_L2 + r.pct_L3]
        rows[("Randomly sampled test flows", NAMES[ds])] = [rnd.get("L1", 0), rnd.get("L2", 0), rnd.get("L3", 0),
                                                            np.nan, np.nan, 100 * lat.llm_called.mean()]
    idx = ["L1: Binary FAISS (benign filter)", "L2: LLM reasoning (RAG)", "L3: Distance-weighted k-NN (terminal)",
           "  of which high-confidence (≥ γ_knn)", "  of which low-confidence (< γ_knn)", "Flows that call the LLM (L2 + L3)"]
    df = pd.DataFrame(rows, index=idx).map(lambda v: "–" if pd.isna(v) else f"{v:.2f}")
    df = df[[c for c in df.columns if c[0] == "Test subsets"] + [c for c in df.columns if c[0] != "Test subsets"]]
    df.columns = [f"{a}: {b}" for a, b in df.columns]
    latex(df.reset_index().rename(columns={"index": "Decision layer"}), "routing_across_layers",
          "Distribution of final predictions across the three decision layers (% of flows), validation-selected "
          "thresholds.", "tab:routing")


def tab_ablation():
    names = {"full": "Full pipeline", "llm_free": "Without LLM (L1 → L3)",
             "no_rag": "Without retrieval context or neighbor verification", "no_binary_filter": "Without binary filter"}
    rows = {n: {} for n in names.values()}
    for ds in ORDER:
        t = test_results(ds)
        t = t[t.thresholds == "validation-selected"].set_index("configuration")
        for k, n in names.items():
            rows[n][f"{NAMES[ds]} Acc. (%)"] = pct(t.loc[k, "accuracy"])
            rows[n][f"{NAMES[ds]} Macro-F1 (%)"] = pct(t.loc[k, "macro_f1"])
    df = pd.DataFrame(rows).T.reset_index().rename(columns={"index": "Configuration"})
    latex(df, "ablation", "Ablation results of ContrastIoT on the 2,000-flow test subsets (seed 42, "
          "validation-selected thresholds).", "tab:ablation")


def tab_baselines():
    methods = [("Random Forest", "Random Forest", "–"), ("XGBoost", "XGBoost", "–"),
               ("MLP (2 hidden layers)", "MLP", "–"), ("ContrastIoT w/o LLM (L1 + L3)", "ContrastIoT without LLM", "Neighbors"),
               ("ContrastIoT (validation-selected thresholds)", "ContrastIoT (full)", "Neighbors + LLM text")]
    rows = []
    S = {ds: pd.read_csv(RESULTS / "s5_baselines" / f"baselines_summary_{ds}.csv") for ds in ORDER}
    for ev, title in (("test LLM subset", "2,000-flow test subsets"), ("full test split", "Full test splits")):
        for key, name, evid in methods:
            row = {"Evaluation": title, "Method": name, "Evidence": evid}
            have = False
            for ds in ORDER:
                g = S[ds][(S[ds].method == key) & (S[ds]["eval"] == ev)]
                if len(g):
                    have = True
                    g = g.iloc[0]
                    full = key.startswith("ContrastIoT (")
                    row[f"{NAMES[ds]} Acc."] = pct(g.accuracy_mean) if full else pm(g.accuracy_mean, g.accuracy_std)
                    row[f"{NAMES[ds]} Macro-F1"] = pct(g.macro_f1_mean) if full else pm(g.macro_f1_mean, g.macro_f1_std)
            if have:
                rows.append(row)
    latex(pd.DataFrame(rows), "baseline_comparison",
          "Comparison of ContrastIoT with supervised baselines (%). Baselines and the LLM-free cascade: mean ± std "
          "over five seeds (LLM-free cascade with default thresholds); full ContrastIoT: seed 42, validation-selected "
          "thresholds.", "tab:baselines")


def tab_latency():
    rows = {}
    for ds in ORDER:
        s = pd.read_csv(RESULTS / "s4_latency" / f"latency_summary_{ds}.csv").set_index("stage")
        info = json.loads((RESULTS / "s4_latency" / f"latency_info_{ds}.json").read_text())
        lat = pd.read_csv(RESULTS / "s4_latency" / f"latency_per_flow_{ds}.csv")
        b = pd.read_csv(RESULTS / "s5_baselines" / f"baselines_raw_{ds}.csv")
        b = b[(b.seed == 42) & (b["eval"] == "test LLM subset")].set_index("method")
        col = {}
        for k, n in (("encode", "Encoding"), ("binary_retrieval", "Binary memory retrieval"),
                     ("attack_retrieval", "Attack memory retrieval"), ("llm", "LLM inference"),
                     ("fallback", "Weighted k-NN fallback")):
            v = s.loc[k, "mean_ms"] if k in s.index else np.nan
            col[f"Component latency (mean, ms): {n}"] = "–" if pd.isna(v) else (f"{v:,.0f}" if v >= 1000 else f"{v:.2f}")
        for k, n in (("end_to_end | exit at L1", "Layer 1 exit (benign)"), ("end_to_end | reaches LLM", "LLM path (escalated flows)")):
            f2 = (lambda x: f"{x:,.0f}") if s.loc[k, "p50_ms"] >= 1000 else (lambda x: f"{x:.2f}")
            col[f"End-to-end (median / P95, ms): {n}"] = f"{f2(s.loc[k, 'p50_ms'])} / {f2(s.loc[k, 'p95_ms'])}"
        col["Mean end-to-end latency (ms)"] = f"{1e3 * lat.end_to_end.mean():,.1f}"
        col["LLM invocation rate (%)"] = f"{100 * info['llm_invocation_rate']:.2f}"
        col["Sequential throughput (flows/s)"] = f"{info['throughput_fps_sequential']:.2f}"
        for m, n in (("Random Forest", "Random Forest"), ("XGBoost", "XGBoost"), ("MLP (2 hidden layers)", "MLP")):
            col[f"Supervised baselines (median prediction latency, ms): {n}"] = f"{b.loc[m, 'lat_ms_p50']:.2f}"
        rows[NAMES[ds]] = col
    df = pd.DataFrame(rows).reset_index().rename(columns={"index": "Metric"})
    latex(df, "latency_and_cost", "Inference latency and computational cost of ContrastIoT (2,000 naturally "
          "distributed test flows per dataset, processed individually with live LLM calls).", "tab:latency")


def tab_faiss():
    g = pd.read_csv(RESULTS / "s6_faiss" / "grid.csv")
    pick = [("binary", "flat_complete", None, None, "Flat, all flows stored"),
            ("binary", "flat", None, None, "Flat, distinct vectors"),
            ("binary", "ivf", 1024, 8, "IVF, nlist = 1024, nprobe = 8"),
            ("binary", "ivf", 1024, 16, "IVF, nlist = 1024, nprobe = 16"),
            ("binary", "hnsw", None, None, "HNSW, M = 32, ef = 64"),
            ("attack", "flat", None, None, "Flat, distinct vectors"),
            ("attack", "ivf", 128, 64, "IVF, nlist = 128, nprobe = 64"),
            ("attack", "ivf", 128, 8, "IVF, nlist = 128, nprobe = 8"),
            ("attack", "ivf", 512, 8, "IVF, nlist = 512, nprobe = 8"),
            ("attack", "hnsw", None, None, "HNSW, M = 32, ef = 64")]
    rows = []
    for mem, ix, nl, npb, name in pick:
        r = g[(g.memory == mem) & (g["index"] == ix)]
        if nl:
            r = r[(r.nlist == nl) & (r.nprobe == npb)]
        r = r.iloc[0]
        if ix == "flat_complete":
            change = "–"
        elif ix == "flat":
            change = "reference"
        else:
            parts = []
            if r.get("new_leaks_vs_flat", 0) or r.get("routing_differs_vs_flat", 0):
                parts.append(f"{int(r.routing_differs_vs_flat)} L1 routings")
            if r.get("L3_label_differs_vs_flat_pct", 0) and r.L3_label_differs_vs_flat_pct > 0:
                parts.append(f"{r.L3_label_differs_vs_flat_pct:.2f}% of L3 labels")
            change = ", ".join(parts) or "none"
        rows.append({"Memory": f"{mem.capitalize()} ({r.n_flows / 1e6:.2f} M)", "Index": name,
                     "Mean latency (ms)": f"{r.lat_mean_ms:.2f}",
                     "Recall@9 (%)": "– (exact)" if pd.isna(r.recall9_tie_aware) else f"{100 * r.recall9_tie_aware:.2f}",
                     "Index size (MB)": f"{r.index_MB:.0f}", "Decision changes": change})
    latex(pd.DataFrame(rows), "faiss_index_cost", "Search cost of selected FAISS indices on the CICIDS2017 memories "
          "(one CPU thread); decision changes are counted against the exact index on the validation queries.", "tab:faiss")
    h = pd.read_csv(RESULTS / "s6_faiss" / "hybrid.csv").set_index("config")
    STATS["faiss_cascade_retrieval_ms"] = {f"{k} ({h.loc[k, 'binary_index']} binary + {h.loc[k, 'attack_index']} attack)":
                                           round(float(h.loc[k, "cascade_retrieval_mean_ms"]), 2) for k in h.index}


def mean_sd(v):
    v = pd.to_numeric(v, errors="coerce").dropna()
    if not len(v):
        return "–"
    return f"{v.mean():.3f}" if len(v) == 1 or not v.std() >= 5e-4 else f"{v.mean():.3f} ± {v.std():.3f}"


def tab_ragas():
    from scipy.stats import mannwhitneyu
    from sklearn.metrics import roc_auc_score
    M = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    rows, st = [], {}
    for ds in ORDER:
        pf = ragas(ds)
        strata = [("All", pf), ("LLM label accepted (L2)", pf[pf.layer == "L2"]),
                  ("LLM label rejected (L3)", pf[pf.layer == "L3"]),
                  ("True benign (escalated)", pf[pf.true_label == benign(ds)])]
        for name, g in strata:
            if not len(g):
                continue
            rows.append({"Dataset": NAMES[ds], "Stratum": name, "n": len(g),
                         "LLM label accuracy": f"{g.label_correct.mean():.3f}", **{m: mean_sd(g[m]) for m in M}})
        acc, rej = pf[pf.layer == "L2"].faithfulness.dropna(), pf[pf.layer == "L3"].faithfulness.dropna()
        u = mannwhitneyu(acc, rej, alternative="two-sided")
        ok = pf.dropna(subset=["faithfulness"])
        st[ds] = {"n_explanations": len(pf), "faithfulness_accepted_mean": round(acc.mean(), 3),
                  "faithfulness_rejected_mean": round(rej.mean(), 3), "mann_whitney_U": float(u.statistic),
                  "mann_whitney_p_two_sided": float(u.pvalue),
                  "auroc_faithfulness_for_llm_label_correct": round(roc_auc_score(ok.label_correct, ok.faithfulness), 2)}
    STATS["ragas"] = st
    latex(pd.DataFrame(rows), "ragas_evaluation", "RAGAS evaluation of the explanations of every test flow that reaches "
          "the LLM (mean ± standard deviation; judge Qwen2.5-14B). LLM label accuracy is the accuracy the LLM label "
          "would have had.", "tab:ragas")


def tab_confidence_bins():
    rows, gate, cites = [], {}, {}
    bins = [("≥ 0.90", 0.90, 9), ("0.75–0.90", 0.75, 0.90), ("0.50–0.75", 0.50, 0.75), ("< 0.50", -1, 0.50)]
    for ds in ORDER:
        e = escalated(ds)
        for name, lo, hi in bins:
            g = e[(e.c_llm >= lo) & (e.c_llm < hi)]
            if not len(g):
                continue
            by = g.layer.map({"L2": "LLM (L2)", "L3": "k-NN (L3)"}).unique()
            rows.append({"Dataset": NAMES[ds], "c_llm": name, "Flows": len(g), "Decided by": " / ".join(sorted(by)),
                         "Final accuracy (%)": f"{100 * (g.pred == g.true_label).mean():.1f}",
                         "LLM label accuracy (%)": f"{100 * g.llm_correct.mean():.1f}"})
        atk = e[~e.is_benign]
        wrong = atk[~atk.llm_correct]
        rej = e[e.layer == "L3"]
        gate[ds] = {"escalated_flows": len(e), "accepted_pct_of_escalated": round(100 * (e.layer == "L2").mean(), 1),
                    "incorrect_llm_labels_on_escalated_attacks": len(wrong),
                    "rejected_by_gate": int((wrong.layer == "L3").sum()),
                    "rejected_pct": round(100 * (wrong.layer == "L3").mean(), 1) if len(wrong) else None,
                    "accepted_llm_label_equals_weighted_knn": bool((e[e.layer == "L2"].llm_label == e[e.layer == "L2"].knn).all()),
                    "rejected_flows": len(rej),
                    "rejected_with_label_carried_by_no_neighbour": int((rej.c_llm == 0).sum()),
                    "knn_correct_on_rejected_pct": round(100 * (rej.pred == rej.true_label).mean(), 1),
                    "rejected_llm_label_correct_pct": round(100 * rej.llm_correct.mean(), 1)}
        cites[ds] = round(100 * e.reasoning.str.contains(r"neighbo", case=False, regex=True).mean(), 1)
    STATS["neighbour_agreement_gate"] = gate
    STATS["escalated_explanations_mentioning_the_neighbours_pct"] = cites
    latex(pd.DataFrame(rows), "escalated_flows_by_confidence", "Escalated test flows grouped by adjusted LLM confidence "
          "c_llm (seed 42, validation-selected thresholds). LLM label accuracy is the accuracy the LLM label would "
          "have achieved.", "tab:cllm")


def flow_features(ds, idx):
    """{feature: scaled value} exactly as placed in the prompt (from the RAGAS context)."""
    for r in read_jsonl(RESULTS / "s7_ragas" / f"ragas_input_{ds}.jsonl"):
        if r["index"] == idx:
            return json.loads(r["retrieved_contexts"][0].split("): ", 1)[1])
    return {}


def cases():
    out = []
    pf = pd.read_csv(RESULTS / "s7_ragas" / "ragas_per_flow.csv")
    for case, ds, idx in CASES:
        e = escalated(ds).set_index("index")
        if idx not in e.index:
            continue
        r = e.loc[idx]
        tot = sum(r.a_counts.values())
        sup = r.a_counts.get(r.llm_label, 0)
        others = ", ".join(f"{disp(k)} x{v}" for k, v in r.a_counts.items() if k != r.llm_label)
        f = pf[(pf.dataset == ds) & (pf["index"] == idx)]
        out.append({"Case": case, "Dataset": NAMES[ds], "Flow": idx, "True class": disp(r.true_label),
                    "LLM label": disp(r.llm_label), "Neighbor support": f"{sup}/{tot}" + (f" ({others})" if others else ""),
                    "c_llm": f"{r.c_llm:.2f}", "Gate": "accepted" if r.layer == "L2" else "rejected",
                    "LLM explanation": r.reasoning,
                    "Final label (layer)": f"{disp(r.pred)} ({r.layer}{', c_knn = %.2f' % r.knn_conf if r.layer == 'L3' else ''})"
                                           f", {'correct' if r.pred == r.true_label else 'wrong'}",
                    "Faithfulness": f"{f.faithfulness.iloc[0]:.3f}" if len(f) else "–"})
    df = pd.DataFrame(out)
    df.to_csv(TAB / "explanation_cases.csv", index=False)
    md = ["# Representative explanations (full LLM text)\n"]
    for _, r in df.iterrows():
        md += [f"## Case {r.Case}: {r.Dataset}, test flow #{r.Flow}, true class {r['True class']}\n",
               f"- LLM label: {r['LLM label']}; neighbour support {r['Neighbor support']}; c_llm = {r.c_llm} ({r.Gate})",
               f"- Final label: {r['Final label (layer)']}; RAGAS faithfulness {r.Faithfulness}\n",
               f"> {r['LLM explanation']}\n"]
    (TAB / "explanation_cases.md").write_text("\n".join(md))
    INDEX.append("| `tables/explanation_cases.csv` / `.md` | Representative explanations of the Layer-2 LLM "
                 "(cases A-E), with the full LLM text. |")
    return df


# ============================================================================== figures
def fig_thresholds():
    plt = plt_setup()
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), dpi=300)
    lab = {"binary": "γ_bin varied", "llm": "γ_llm varied", "knn": "γ_knn varied"}
    mk = {"binary": "o", "llm": "s", "knn": "^"}
    cl = {"binary": "#2a78d6", "llm": "#eb6834", "knn": "#1baf7a"}
    for j, ds in enumerate(ORDER):
        sel = summary(ds)["selected"]["binary"]
        for i, (f, yl) in enumerate(((f"sweep_val_{ds}.csv", "Validation macro-F1 (%)"),
                                     (f"sensitivity_test_{ds}.csv", "Test macro-F1 (%)"))):
            s = pd.read_csv(RESULTS / "s3_cascade" / f)
            ax = axes[i, j]
            for w in ("binary", "llm", "knn"):
                g = s[s.varied == w]
                ax.plot(g.value, 100 * g.macro_f1, marker=mk[w], ms=4, lw=1.5, color=cl[w], label=lab[w])
            ax.axvline(sel, color=INK, ls=":", lw=0.8)
            ax.ticklabel_format(axis="y", useOffset=False)
            style(ax, NAMES[ds] if i == 0 else None, "Threshold value γ" if i == 1 else None, yl if j == 0 else None)
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "threshold_sensitivity", "Sensitivity of the macro-F1 to each confidence threshold on the "
         "validation (top) and test (bottom) subsets; dotted line: selected γ_bin.")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), dpi=300)
    for ax, ds in zip(axes, ORDER):
        s = pd.read_csv(RESULTS / "s3_cascade" / f"sensitivity_test_{ds}.csv")
        g = s[s.varied == "binary"]
        ax.plot(g.value, 100 * g.fpr, marker="o", ms=4, lw=1.5, color="#2a78d6", label="FPR (benign flagged as attack)")
        ax.plot(g.value, 100 * g.fnr, marker="s", ms=4, lw=1.5, color="#eb6834", label="FNR (attack exits as benign)")
        ax.axvline(summary(ds)["selected"]["binary"], color=INK, ls=":", lw=0.8)
        style(ax, NAMES[ds], "γ_bin", "Rate (%)" if ds == ORDER[0] else None)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.legend(h, l, frameon=False, fontsize=7.5, loc="upper center", ncol=2)
    save(fig, "fpr_fnr_vs_gamma_bin", "Effect of the Layer-1 threshold γ_bin on FPR and FNR on the test "
         "subsets; dotted lines: validation-selected thresholds.")


def per_class(ds, th="validation-selected"):
    p = predictions(ds, th)
    r = p.groupby("true_label").apply(lambda g: pd.Series({"n": len(g), "recall": (g.pred == g.name).mean()}),
                                      include_groups=False)
    return r.sort_values(["recall", "n"], ascending=[True, True])


def fig_per_class_recall():
    plt = plt_setup()
    fig = plt.figure(figsize=(10, 6.5), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[10, 3])
    axes = {"cicids2017": fig.add_subplot(gs[:, 0]), "rtiot2022": fig.add_subplot(gs[0, 1]),
            "wustl_ehms2020": fig.add_subplot(gs[1, 1])}
    rows = []
    for ds, ax in axes.items():
        r = per_class(ds)
        ylab = [f"{disp(c, True)} ({int(n)})" for c, n in zip(r.index, r.n)]
        ax.barh(range(len(r)), 100 * r.recall, color=COL[ds], height=0.7)
        for k, v in enumerate(r.recall):
            ax.text(100 * v + 1, k, f"{100 * v:.1f}", va="center", fontsize=6.5, color=INK)
        ax.set_yticks(range(len(r)), ylab, fontsize=7)
        ax.set_xlim(0, 112)
        style(ax, NAMES[ds], "Recall (%)" if ds != "rtiot2022" else None)
        rows += [{"dataset": ds, "class": c, "n": int(n), "recall": v} for c, n, v in zip(r.index, r.n, r.recall)]
    pd.DataFrame(rows).to_csv(FIG / "per_class_recall.csv", index=False)
    fig.tight_layout()
    save(fig, "per_class_recall", "Per-class recall of ContrastIoT on the 2,000-flow test subsets (number of "
         "test flows in parentheses). Values: per_class_recall.csv.")


def confusion(ax, ds, th, title):
    p = predictions(ds, th)
    labels = sorted(set(p.true_label) | set(p.pred))
    m = pd.crosstab(p.true_label, p.pred).reindex(index=labels, columns=labels, fill_value=0)
    norm = m.div(m.sum(1).replace(0, 1), axis=0).to_numpy()
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = m.iat[i, j]
            if v:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=6,
                        color="white" if norm[i, j] > 0.5 else INK)
    names = [disp(c, True) for c in labels]
    ax.set_xticks(range(len(labels)), names, rotation=50, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(labels)), names, fontsize=6.5)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title, fontsize=9, loc="left", fontweight="bold", color=INK)
    m.to_csv(FIG / f"confusion_{ds}_{th}.csv")


def fig_confusion():
    plt = plt_setup()
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), dpi=300, gridspec_kw={"width_ratios": [16, 10]})
    confusion(axes[0], "cicids2017", "validation-selected", "(a) CICIDS2017")
    confusion(axes[1], "rtiot2022", "validation-selected", "(b) RT-IoT22")
    fig.tight_layout()
    save(fig, "confusion_matrices_cicids2017_rtiot22", "Confusion matrices on the CICIDS2017 and RT-IoT22 test "
         "subsets (counts: confusion_*.csv).")
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.4), dpi=300)
    d, s = summary("wustl_ehms2020")["default"]["binary"], summary("wustl_ehms2020")["selected"]["binary"]
    confusion(axes[0], "wustl_ehms2020", "default", f"(a) γ_bin = {d:.2f}")
    confusion(axes[1], "wustl_ehms2020", "validation-selected", f"(b) γ_bin = {s:.2f} (selected)")
    fig.tight_layout()
    save(fig, "confusion_matrices_wustl_ehms2020", "Confusion matrices on the WUSTL-EHMS-2020 test subset with the default and "
         "the validation-selected Layer-1 threshold.")


def fig_confidence():
    plt = plt_setup()
    c = pd.read_csv(RESULTS / "s2_representation" / "confidence_per_seed.csv")
    c = c[c.split == "val"]
    edges = np.round(np.arange(0.5, 1.0001, 0.05), 2)
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.5), dpi=300, sharey=True)
    st = {}
    for i, (conf, name) in enumerate((("c_b", "c_b (Layer 1)"), ("c_knn", "c_knn (Layer 3)"))):
        for j, ds in enumerate(ORDER):
            ax = axes[i, j]
            for k, (corr, colr, lbl) in enumerate(((True, "#2a78d6", "Correct"), (False, "#eb6834", "Incorrect"))):
                g = c[(c.dataset == ds) & (c.confidence == conf) & (c.correct == corr)]
                vals = {}
                for v in g["values"]:
                    for x, n in json.loads(v).items():
                        vals[float(x)] = vals.get(float(x), 0) + n
                x = np.repeat(list(vals), list(vals.values())) if vals else np.array([])
                h = np.histogram(np.clip(x, 0.5, 1.0), bins=edges)[0]
                share = 100 * h / max(h.sum(), 1)
                ax.bar(edges[:-1] + 0.0125 + 0.025 * k, share, width=0.024, color=colr,
                       label=f"{lbl} (n={int(g.n.sum()):,})")
                if conf == "c_b":
                    st.setdefault(ds, {})[("correct" if corr else "incorrect")] = {
                        "n": int(len(x)), "pct_eq_1": round(100 * float(np.mean(x >= 0.999)), 1),
                        "pct_below_0.85": round(100 * float(np.mean(x < 0.85)), 1)}
            ax.legend(frameon=False, fontsize=6.5)
            style(ax, f"{NAMES[ds]}: {name}", "Confidence (bins of 0.05)" if i == 1 else None,
                  "Share of predictions (%)" if j == 0 else None)
    STATS["layer1_confidence_validation_5_seeds"] = st
    fig.tight_layout()
    save(fig, "confidence_correct_vs_incorrect", "Distribution of c_b (top) and c_knn (bottom) for correct and "
         "incorrect decisions on the validation split (five seeds, retrieval layers only, γ_bin = 0.85).")


def fig_latency():
    plt = plt_setup()
    fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=300)
    for ds in ORDER:
        d = pd.read_csv(RESULTS / "s4_latency" / f"latency_per_flow_{ds}.csv")
        v = np.sort(d.end_to_end.values * 1e3)
        ax.plot(v, 100 * np.arange(1, len(v) + 1) / len(v), color=COL[ds], lw=2,
                label=f"{NAMES[ds]} (LLM called for {100 * d.llm_called.mean():.1f}% of flows)")
    ax.set_xscale("log")
    style(ax, None, "End-to-end latency per flow (ms, log scale)", "Cumulative share of flows (%)")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "latency_cdf", "Cumulative distribution of the end-to-end latency per flow on 2,000 naturally "
         "distributed test flows per dataset.")


def fig_faiss():
    for src, name, what in (("fig_recall_vs_latency", "faiss_recall_vs_latency",
                             "Retrieval quality versus mean search latency for Flat, IVF and HNSW indices (CICIDS2017)."),
                            ("fig_latency_vs_memory_size", "faiss_latency_vs_memory_size",
                             "Mean search latency as the CICIDS2017 memories grow.")):
        for ext in ("png",):
            shutil.copy(RESULTS / "s6_faiss" / f"{src}.{ext}", FIG / f"{name}.{ext}")
        INDEX.append(f"| `figures/{name}.png` | {what} (drawn by s6_faiss.py) |")


def fig_ragas():
    plt = plt_setup()
    M = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=300)
    ax = axes[0]
    pos, data, cols = [], [], []
    for j, ds in enumerate(ORDER):
        pf = ragas(ds)
        for k, (lay, colr) in enumerate((("L2", "#2a78d6"), ("L3", "#eb6834"))):
            v = pd.to_numeric(pf[pf.layer == lay].faithfulness, errors="coerce").dropna()
            pos.append(3 * j + k)
            data.append(v.values)
            cols.append(colr)
            ax.text(3 * j + k, 1.04, f"n={len(v)}", ha="center", fontsize=6, color=MUTED)
    bp = ax.boxplot(data, positions=pos, widths=0.7, patch_artist=True, showfliers=False,
                    medianprops={"color": INK}, showmeans=True,
                    meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": INK, "markersize": 4})
    for b, colr in zip(bp["boxes"], cols):
        b.set_facecolor(colr)
    ax.set_xticks([0.5, 3.5, 6.5], [NAMES[d] for d in ORDER])
    ax.set_ylim(-0.05, 1.1)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#2a78d6", label="LLM label accepted (Layer 2)"),
                       Patch(color="#eb6834", label="LLM label rejected (Layer 3)")], frameon=False, fontsize=7,
              loc="upper right", bbox_to_anchor=(1, 1.2), ncol=2)
    style(ax, "(a) Faithfulness by gate decision", None, "RAGAS faithfulness")
    ax = axes[1]
    for j, ds in enumerate(ORDER):
        pf = ragas(ds)
        ax.bar(np.arange(4) + 0.27 * (j - 1), [pd.to_numeric(pf[m], errors="coerce").mean() for m in M], width=0.26,
               color=COL[ds], label=NAMES[ds])
    ax.set_xticks(range(4), ["Faithfulness", "Answer\nrelevancy", "Context\nprecision", "Context\nrecall"])
    ax.legend(frameon=False, fontsize=7)
    style(ax, "(b) Mean RAGAS scores (all escalated flows)", None, "Mean score")
    fig.tight_layout()
    save(fig, "ragas_scores", "RAGAS evaluation of the explanations of all escalated test flows: (a) faithfulness by "
         "gate decision, (b) mean of the four metrics per dataset.")


def fig_explanation_case(case_df):
    """Complete explanation of case A as the analyst receives it."""
    plt = plt_setup()
    case, ds, idx = CASES[0]
    e = escalated(ds).set_index("index")
    if idx not in e.index:
        return
    r = e.loc[idx]
    feats = flow_features(ds, idx)
    cited = [f for f in feats if re.search(re.escape(f), r.reasoning, re.I)]
    others = sorted((f for f in feats if f not in cited), key=lambda f: -abs(feats[f]))[:4]
    fig = plt.figure(figsize=(10, 5.4), dpi=300)
    gs = fig.add_gridspec(3, 2, height_ratios=[3.0, 0.75, 0.45], width_ratios=[1.25, 1], hspace=0.6)
    ax = fig.add_subplot(gs[0, 0])
    names = cited + others
    vals = [feats[f] for f in names]
    ax.barh(range(len(names)), vals, color=["#1f4e79"] * len(cited) + ["#c8c8c8"] * len(others), height=0.6)
    for k, v in enumerate(vals):
        ax.text(v + (0.05 if v >= 0 else -0.05), k, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.invert_yaxis()
    ax.axvline(0, color=INK, lw=0.6)
    style(ax, "(a) Flow features", "Standardized value")
    ax.text(0, 1.015, "dark: cited in the explanation; light: largest deviations not cited", transform=ax.transAxes,
            fontsize=6.5, color=MUTED, va="bottom")
    ax.set_title("(a) Flow features", loc="left", pad=14, fontsize=9, fontweight="bold", color=INK)
    ax.set_xlim(min(vals + [0]) - 0.6, max(vals + [0]) + 0.6)
    ax = fig.add_subplot(gs[0, 1])
    ax.axis("off")
    rows = [[str(k + 1), ", ".join(f"{disp(l)}" + (f" x{c}" if c > 1 else "") for l, c in g.items()), f"{d:.4f}"]
            for k, (d, g) in enumerate(r.a_groups)]
    t = ax.table(cellText=rows, colLabels=["Rank", "Label", "Squared L2 distance"], loc="upper center", cellLoc="left")
    t.auto_set_font_size(False)
    t.set_fontsize(7.5)
    t.scale(1, 1.4)
    sup = r.a_counts.get(r.llm_label, 0)
    ax.set_title("(b) Retrieved attack-memory neighbours", fontsize=9, loc="left", fontweight="bold", color=INK)
    ax.text(0, 0.35, f"Neighbour support for the LLM label: {sup}/{sum(r.a_counts.values())}", fontsize=8,
            fontweight="bold", color="#1b7a3d", transform=ax.transAxes)
    ax = fig.add_subplot(gs[1, :])
    ax.axis("off")
    import textwrap
    ax.text(0, 1, "(c) Layer-2 explanation (Mistral 7B, verbatim)", fontsize=9, fontweight="bold", va="top")
    ax.text(0, 0.62, "\n".join(textwrap.wrap(f"Predicted class: {disp(r.llm_label)}. Confidence: {r.llm_raw_conf}. "
                                             f"Reasoning: {r.reasoning}", 150)), fontsize=7.2, va="top")
    ax = fig.add_subplot(gs[2, :])
    ax.axis("off")
    faith = case_df.set_index("Case").loc[case, "Faithfulness"]
    path = (f"Decision path:  Layer 1: no confident benign exit, flow escalated  →  Layer 2 (LLM): {disp(r.llm_label)}, "
            f"self-reported confidence {r.llm_raw_conf}  →  gate: min({r.llm_raw_conf}, 0.95) × {sup}/{sum(r.a_counts.values())}"
            f" = {r.c_llm:.2f} ≥ γ_llm = 0.75, LLM label accepted  →  final: {disp(r.pred)} "
            f"({'correct' if r.pred == r.true_label else 'wrong'});  RAGAS faithfulness {faith}")
    ax.text(0, 1.0, "(d)", fontsize=9, fontweight="bold", va="top")
    ax.text(0.03, 1.0, "\n".join(textwrap.wrap(path, 160)), fontsize=7.2, va="top")
    fig.suptitle(f"{NAMES[ds]} · test flow #{idx}   |   True class: {disp(r.true_label)}   |   "
                 f"Final label: {disp(r.pred)}", fontsize=9.5, fontweight="bold", x=0.01, ha="left")
    save(fig, "explanation_case_A", "Retrieval-grounded explanation of case A (CICIDS2017 test flow #399579): "
         "features, retrieved neighbours, verbatim explanation and decision path.")


# ============================================================================== main
def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (tab_datasets, tab_encoder, tab_thresholds, tab_overall, tab_copies, tab_routing, tab_ablation, tab_baselines, tab_latency, tab_faiss,
              tab_ragas, tab_confidence_bins, fig_thresholds, fig_per_class_recall, fig_confusion, fig_confidence, fig_latency, fig_faiss, fig_ragas):
        f()
        log(f"s9: {f.__name__} done", "s9")
    fig_explanation_case(cases())
    (OUT / "text_statistics.json").write_text(json.dumps(STATS, indent=1, default=str))
    INDEX.append("| `text_statistics.json` | Values quoted in the text: copies vs novel flows, Layer-1 confidence, "
                 "RAGAS tests, neighbour-agreement gate, FAISS cascade retrieval time. |")
    INDEX.sort()
    (OUT / "README.md").write_text("# Tables and figures of the paper\n\nGenerated by `experiments/s9_paper_outputs.py` "
                                   "from the step outputs in `results/`.\n\n| File | Content |\n|---|---|\n"
                                   + "\n".join(INDEX) + "\n")
    log(f"s9: {len(INDEX)} outputs written to {OUT}", "s9")


if __name__ == "__main__":
    run_main(main)
