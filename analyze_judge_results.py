import argparse
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_judge_results(json_file: str):
    if not os.path.exists(json_file):
        raise FileNotFoundError(f"Fichier introuvable : {json_file}")

    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("Le fichier JSON du juge doit contenir un objet avec metadata/summary/evaluations.")

    evaluations = data.get("evaluations", [])
    metadata = data.get("metadata", {})
    summary = data.get("summary_by_system", {})

    if not evaluations:
        raise ValueError("Le fichier JSON ne contient aucune évaluation.")

    df = pd.DataFrame(evaluations)
    return metadata, summary, df


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["provider"] = df["provider"].astype(str)
    df["model"] = df["model"].astype(str)
    df["agent"] = df["agent"].astype(str)
    df["task_id"] = pd.to_numeric(df["task_id"], errors="coerce")
    df["judge_score"] = pd.to_numeric(df["judge_score"], errors="coerce")
    df["judge_confidence"] = pd.to_numeric(df["judge_confidence"], errors="coerce")
    df["benchmark_success_num"] = df["benchmark_success"].astype(bool).astype(int)
    df["judge_pass_num"] = df["judge_verdict"].astype(str).str.lower().eq("pass").astype(int)
    df["judge_format_ok_num"] = df["judge_format_ok"].astype(bool).astype(int)
    df["judge_correctness_ok_num"] = df["judge_correctness_ok"].astype(bool).astype(int)
    df["system_label"] = df["provider"] + " / " + df["model"]
    df["full_label"] = df["provider"] + " / " + df["model"] + " | " + df["agent"]
    return df


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby(["provider", "model", "agent", "system_label", "full_label"], dropna=False)
        .agg(
            n=("task_id", "count"),
            benchmark_passes=("benchmark_success_num", "sum"),
            benchmark_pass_rate=("benchmark_success_num", lambda s: round(float(np.mean(s)) * 100, 2)),
            judge_passes=("judge_pass_num", "sum"),
            judge_pass_rate=("judge_pass_num", lambda s: round(float(np.mean(s)) * 100, 2)),
            avg_judge_score=("judge_score", "mean"),
            avg_judge_confidence=("judge_confidence", "mean"),
            format_ok_rate=("judge_format_ok_num", lambda s: round(float(np.mean(s)) * 100, 2)),
            correctness_ok_rate=("judge_correctness_ok_num", lambda s: round(float(np.mean(s)) * 100, 2)),
        )
        .reset_index()
    )

    grouped["avg_judge_score"] = grouped["avg_judge_score"].round(3)
    grouped["avg_judge_confidence"] = grouped["avg_judge_confidence"].round(3)
    grouped["auto_vs_judge_gap"] = (grouped["judge_pass_rate"] - grouped["benchmark_pass_rate"]).round(2)
    grouped = grouped.sort_values(
        by=["judge_pass_rate", "avg_judge_score", "correctness_ok_rate"],
        ascending=[False, False, False]
    ).reset_index(drop=True)
    grouped["rank_judge"] = np.arange(1, len(grouped) + 1)
    return grouped


def build_task_heatmap(df: pd.DataFrame, metric: str):
    pivot = df.pivot_table(index="full_label", columns="task_id", values=metric, aggfunc="mean").fillna(0)
    return pivot.sort_index()


def save_table_image(df: pd.DataFrame, title: str, output_path: str, nrows: int = None):
    shown = df.copy() if nrows is None else df.head(nrows).copy()

    fig_h = max(3, 0.55 * (len(shown) + 2))
    fig, ax = plt.subplots(figsize=(18, fig_h))
    ax.axis("off")
    ax.set_title(title, fontsize=16, fontweight="bold", pad=16)

    display_df = shown.copy()
    for col in display_df.columns:
        if pd.api.types.is_numeric_dtype(display_df[col]):
            if "rate" in col or "gap" in col:
                display_df[col] = display_df[col].map(lambda x: f"{x:.2f}")
            elif "score" in col or "confidence" in col:
                display_df[col] = display_df[col].map(lambda x: f"{x:.3f}")
            else:
                display_df[col] = display_df[col].map(lambda x: f"{x:,.0f}")

    table = ax.table(
        cellText=display_df.values,
        colLabels=display_df.columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.4)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_bar(plot_df: pd.DataFrame, xcol: str, ycol: str, title: str, ylabel: str, output_path: str, kind: str = "float"):
    plt.figure(figsize=(16, 8))
    plt.bar(plot_df[xcol], plot_df[ycol])
    plt.title(title, fontsize=16, fontweight="bold")
    plt.ylabel(ylabel, fontsize=12, fontweight="bold")
    plt.xticks(rotation=35, ha="right")
    plt.grid(axis="y", alpha=0.3, linestyle="--")

    ymax = max(float(plot_df[ycol].max()), 1e-9)
    for i, v in enumerate(plot_df[ycol]):
        if kind == "percent":
            label = f"{v:.1f}%"
        elif kind == "score":
            label = f"{v:.2f}"
        else:
            label = f"{v:.2f}"
        plt.text(i, float(v) + ymax * 0.02, label, ha="center", va="bottom", fontsize=10, fontweight="bold")

    if kind == "percent":
        plt.ylim(0, 110)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_grouped_pass_rates(summary_df: pd.DataFrame, output_path: str):
    plot_df = summary_df.sort_values("judge_pass_rate", ascending=False).copy()
    x = np.arange(len(plot_df))
    width = 0.35

    plt.figure(figsize=(16, 8))
    plt.bar(x - width/2, plot_df["benchmark_pass_rate"], width=width, label="Validation automatique")
    plt.bar(x + width/2, plot_df["judge_pass_rate"], width=width, label="LLM-as-a-Judge")

    plt.xticks(x, plot_df["full_label"], rotation=35, ha="right")
    plt.ylabel("Taux de réussite (%)", fontsize=12, fontweight="bold")
    plt.title("Comparaison Validation automatique vs LLM-as-a-Judge", fontsize=16, fontweight="bold")
    plt.ylim(0, 110)
    plt.grid(axis="y", alpha=0.3, linestyle="--")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_heatmap(pivot: pd.DataFrame, title: str, output_path: str, mode: str = "percent"):
    fig, ax = plt.subplots(figsize=(max(10, 0.9 * len(pivot.columns) + 6), max(5, 0.6 * len(pivot.index) + 3)))
    im = ax.imshow(pivot.values, aspect="auto")
    plt.colorbar(im, ax=ax)

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels([f"T{int(c)}" for c in pivot.columns], rotation=35, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title(title, fontsize=16, fontweight="bold")

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.iloc[i, j]
            if mode == "percent":
                label = f"{val * 100:.0f}%"
            else:
                label = f"{val:.1f}"
            ax.text(j, i, label, ha="center", va="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_error_flags(df: pd.DataFrame, output_path: str):
    counts = defaultdict(int)
    for flags in df["judge_error_flags"]:
        if isinstance(flags, list):
            for flag in flags:
                counts[flag] += 1

    if not counts:
        counts["no_flags"] = 1

    err_df = pd.DataFrame({"flag": list(counts.keys()), "count": list(counts.values())}).sort_values("count", ascending=False)

    plt.figure(figsize=(12, 6))
    plt.bar(err_df["flag"], err_df["count"])
    plt.title("Distribution des flags d'erreur du juge", fontsize=16, fontweight="bold")
    plt.ylabel("Nombre d'occurrences", fontsize=12, fontweight="bold")
    plt.xticks(rotation=30, ha="right")
    plt.grid(axis="y", alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def build_disagreement_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["disagreement_type"] = np.where(
        (out["benchmark_success_num"] == 1) & (out["judge_pass_num"] == 0),
        "false_positive_auto",
        np.where(
            (out["benchmark_success_num"] == 0) & (out["judge_pass_num"] == 1),
            "false_negative_auto",
            "agreement"
        )
    )
    disagreements = out[out["disagreement_type"] != "agreement"].copy()

    if disagreements.empty:
        return disagreements

    disagreements = disagreements[[
        "task_id", "task_name", "provider", "model", "agent",
        "benchmark_success", "judge_verdict", "judge_score",
        "judge_confidence", "judge_reason", "disagreement_type"
    ]]
    return disagreements.sort_values(
        ["disagreement_type", "provider", "model", "agent", "task_id"]
    ).reset_index(drop=True)


def write_markdown_report(metadata: dict, summary_df: pd.DataFrame, disagreements: pd.DataFrame, output_dir: str, source_json: str):
    with open(os.path.join(output_dir, "judge_report.md"), "w", encoding="utf-8") as f:
        f.write("# Rapport d'analyse du juge LLM\n\n")
        f.write(f"- Source JSON : `{source_json}`\n")
        f.write(f"- Modèle juge : `{metadata.get('judge_model', 'inconnu')}`\n")
        f.write(f"- Entrées évaluées : {metadata.get('evaluated_entries', 'N/A')}\n")
        f.write(f"- Tokens juge totaux : {metadata.get('judge_total_tokens', 'N/A')}\n\n")

        f.write("## Classement par le juge\n\n")
        f.write("| Système | Auto pass rate | Judge pass rate | Avg judge score | Gap |\n")
        f.write("|---|---:|---:|---:|---:|\n")
        for _, row in summary_df.iterrows():
            f.write(
                f"| {row['full_label']} | {row['benchmark_pass_rate']:.2f}% | {row['judge_pass_rate']:.2f}% | "
                f"{row['avg_judge_score']:.3f} | {row['auto_vs_judge_gap']:.2f} |\n"
            )

        f.write("\n## Désaccords auto vs juge\n\n")
        if disagreements.empty:
            f.write("Aucun désaccord détecté.\n")
        else:
            f.write("| Task | Système | Auto | Judge | Score | Type |\n")
            f.write("|---:|---|---|---|---:|---|\n")
            for _, row in disagreements.head(30).iterrows():
                system = f"{row['provider']}/{row['model']} - {row['agent']}"
                f.write(
                    f"| {int(row['task_id'])} | {system} | {row['benchmark_success']} | "
                    f"{row['judge_verdict']} | {row['judge_score']} | {row['disagreement_type']} |\n"
                )


def main():
    parser = argparse.ArgumentParser(description="Analyse les résultats produits par evaluate_with_chatgpt_adapted.py")
    parser.add_argument("judge_json", help="Chemin vers evaluations_llm_judge.json")
    args = parser.parse_args()

    source_json = args.judge_json
    base_dir = os.path.dirname(source_json) or "."
    output_dir = os.path.join(base_dir, "judge_analysis")
    os.makedirs(output_dir, exist_ok=True)

    metadata, summary_raw, df = load_judge_results(source_json)
    df = add_labels(df)
    summary_df = build_summary(df)
    disagreements = build_disagreement_table(df)

    df.to_csv(os.path.join(output_dir, "judge_evaluations_flat.csv"), index=False, encoding="utf-8-sig")
    summary_df.to_csv(os.path.join(output_dir, "judge_summary_by_system.csv"), index=False, encoding="utf-8-sig")
    disagreements.to_csv(os.path.join(output_dir, "judge_disagreements.csv"), index=False, encoding="utf-8-sig")

    plot_grouped_pass_rates(summary_df, os.path.join(output_dir, "judge_auto_vs_llm_pass_rate.png"))
    plot_bar(
        summary_df.sort_values("judge_pass_rate", ascending=False),
        "full_label", "judge_pass_rate",
        "Taux de réussite selon le juge LLM", "Judge pass rate (%)",
        os.path.join(output_dir, "judge_pass_rate_by_system.png"),
        kind="percent"
    )
    plot_bar(
        summary_df.sort_values("avg_judge_score", ascending=False),
        "full_label", "avg_judge_score",
        "Score moyen attribué par le juge", "Score moyen (1-5)",
        os.path.join(output_dir, "judge_avg_score_by_system.png"),
        kind="score"
    )
    plot_bar(
        summary_df.sort_values("auto_vs_judge_gap", ascending=False),
        "full_label", "auto_vs_judge_gap",
        "Écart entre validation automatique et juge LLM", "Gap (points de %)",
        os.path.join(output_dir, "judge_gap_auto_vs_llm.png"),
        kind="float"
    )
    plot_bar(
        summary_df.sort_values("correctness_ok_rate", ascending=False),
        "full_label", "correctness_ok_rate",
        "Taux de correction jugée correcte", "Correctness OK rate (%)",
        os.path.join(output_dir, "judge_correctness_ok_rate.png"),
        kind="percent"
    )
    plot_bar(
        summary_df.sort_values("format_ok_rate", ascending=False),
        "full_label", "format_ok_rate",
        "Taux de conformité de format", "Format OK rate (%)",
        os.path.join(output_dir, "judge_format_ok_rate.png"),
        kind="percent"
    )

    heatmap_pass = build_task_heatmap(df, "judge_pass_num")
    plot_heatmap(
        heatmap_pass,
        "Heatmap des verdicts du juge par tâche",
        os.path.join(output_dir, "judge_heatmap_pass_by_task.png"),
        mode="percent"
    )

    heatmap_score = build_task_heatmap(df, "judge_score")
    plot_heatmap(
        heatmap_score,
        "Heatmap des scores du juge par tâche",
        os.path.join(output_dir, "judge_heatmap_score_by_task.png"),
        mode="score"
    )

    plot_error_flags(df, os.path.join(output_dir, "judge_error_flags_distribution.png"))

    save_table_image(
        summary_df[[
            "rank_judge", "full_label", "benchmark_pass_rate", "judge_pass_rate",
            "avg_judge_score", "avg_judge_confidence",
            "format_ok_rate", "correctness_ok_rate", "auto_vs_judge_gap"
        ]],
        "Résumé par système selon le juge",
        os.path.join(output_dir, "judge_summary_table.png")
    )

    if not disagreements.empty:
        save_table_image(
            disagreements[[
                "task_id", "provider", "model", "agent",
                "benchmark_success", "judge_verdict", "judge_score",
                "disagreement_type"
            ]],
            "Principaux désaccords benchmark vs juge",
            os.path.join(output_dir, "judge_disagreements_table.png"),
            nrows=min(25, len(disagreements))
        )

    write_markdown_report(metadata, summary_df, disagreements, output_dir, source_json)

    print("=" * 80)
    print("ANALYSE DU JUGE TERMINÉE")
    print("=" * 80)
    print(f"Source JSON      : {source_json}")
    print(f"Dossier de sortie: {os.path.abspath(output_dir)}")
    print("\nFichiers générés :")
    for name in sorted(os.listdir(output_dir)):
        print(f" - {name}")
    print("=" * 80)


if __name__ == "__main__":
    main()
