import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_results(json_file: str) -> pd.DataFrame:
    if not os.path.exists(json_file):
        raise FileNotFoundError(f"Fichier introuvable : {json_file}")

    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list) or not data:
        raise ValueError("Le fichier JSON doit contenir une liste non vide de résultats.")

    df = pd.DataFrame(data)
    required = [
        "provider", "model", "agent", "task_id", "task_name", "category",
        "success", "time_sec", "total_tokens", "estimated_cost"
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans le JSON : {missing}")

    df["provider"] = df["provider"].astype(str)
    df["model"] = df["model"].astype(str)
    df["agent"] = df["agent"].astype(str)
    df["category"] = df["category"].astype(str)
    df["task_id"] = pd.to_numeric(df["task_id"], errors="coerce")
    df["success"] = df["success"].astype(bool)
    df["time_sec"] = pd.to_numeric(df["time_sec"], errors="coerce").fillna(0.0)
    df["total_tokens"] = pd.to_numeric(df["total_tokens"], errors="coerce").fillna(0)
    df["estimated_cost"] = pd.to_numeric(df["estimated_cost"], errors="coerce").fillna(0.0)

    df["system_label"] = df["provider"] + " / " + df["model"]
    df["full_label"] = df["provider"] + " / " + df["model"] + " | " + df["agent"]
    return df


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby(["provider", "model", "agent", "system_label", "full_label"], dropna=False)
        .agg(
            tasks=("task_id", "count"),
            success_count=("success", "sum"),
            success_rate=("success", lambda s: round(float(np.mean(s)) * 100, 2)),
            total_cost=("estimated_cost", "sum"),
            total_time=("time_sec", "sum"),
            avg_time=("time_sec", "mean"),
            total_tokens=("total_tokens", "sum"),
            avg_tokens=("total_tokens", "mean"),
        )
        .reset_index()
    )

    eps = 1e-9
    grouped["efficiency_score"] = (
        (grouped["success_rate"] / 100.0)
        / (
            (grouped["total_cost"] + eps) ** 0.45
            * (grouped["avg_time"] + eps) ** 0.25
            * (grouped["avg_tokens"] + eps) ** 0.15
        )
    ).round(6)

    grouped = grouped.sort_values(
        by=["success_rate", "efficiency_score", "total_cost"],
        ascending=[False, False, True]
    ).reset_index(drop=True)
    grouped["rank_final"] = np.arange(1, len(grouped) + 1)
    return grouped


def build_model_summary(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby(["provider", "model", "system_label"], dropna=False)
        .agg(
            tasks=("task_id", "count"),
            success_count=("success", "sum"),
            success_rate=("success", lambda s: round(float(np.mean(s)) * 100, 2)),
            total_cost=("estimated_cost", "sum"),
            total_time=("time_sec", "sum"),
            total_tokens=("total_tokens", "sum"),
        )
        .reset_index()
    )
    return grouped.sort_values(["success_rate", "total_cost"], ascending=[False, True]).reset_index(drop=True)


def save_table_image(df: pd.DataFrame, title: str, output_path: str, nrows: int = 10) -> None:
    shown = df.head(nrows).copy()
    fig_h = max(3, 0.55 * (len(shown) + 2))
    fig, ax = plt.subplots(figsize=(16, fig_h))
    ax.axis("off")
    ax.set_title(title, fontsize=16, fontweight="bold", pad=16)

    display_df = shown.copy()
    for col in display_df.columns:
        if pd.api.types.is_numeric_dtype(display_df[col]):
            if "rate" in col or "score" in col:
                display_df[col] = display_df[col].map(lambda x: f"{x:.2f}")
            elif "cost" in col:
                display_df[col] = display_df[col].map(lambda x: f"${x:.4f}")
            elif "time" in col:
                display_df[col] = display_df[col].map(lambda x: f"{x:.2f}s")
            else:
                display_df[col] = display_df[col].map(lambda x: f"{x:,.0f}")

    table = ax.table(cellText=display_df.values, colLabels=display_df.columns, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.4)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_bar(plot_df: pd.DataFrame, xcol: str, ycol: str, title: str, ylabel: str, output_path: str, fmt: str) -> None:
    plt.figure(figsize=(16, 8))
    plt.bar(plot_df[xcol], plot_df[ycol])
    plt.ylabel(ylabel, fontsize=12, fontweight="bold")
    plt.title(title, fontsize=16, fontweight="bold")
    plt.xticks(rotation=35, ha="right")
    plt.grid(axis="y", alpha=0.3, linestyle="--")

    ymax = max(float(plot_df[ycol].max()), 1e-9)
    for i, v in enumerate(plot_df[ycol]):
        if fmt == "percent":
            label = f"{v:.1f}%"
        elif fmt == "usd":
            label = f"${v:.4f}"
        elif fmt == "seconds":
            label = f"{v:.2f}s"
        elif fmt == "int":
            label = f"{int(v):,}"
        else:
            label = f"{v:.3f}"
        plt.text(i, float(v) + ymax * 0.02, label, ha="center", va="bottom", fontsize=10, fontweight="bold")

    if fmt == "percent":
        plt.ylim(0, 110)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_heatmap(pivot: pd.DataFrame, title: str, output_path: str, mode: str) -> None:
    fig, ax = plt.subplots(figsize=(max(10, 2 * len(pivot.columns)), max(4, 0.8 * len(pivot.index) + 2)))
    im = ax.imshow(pivot.values, aspect="auto")
    plt.colorbar(im, ax=ax)

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title(title, fontsize=16, fontweight="bold")

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.iloc[i, j]
            if mode == "percent":
                label = f"{val:.1f}%"
            elif mode == "usd":
                label = f"${val:.4f}"
            elif mode == "seconds":
                label = f"{val:.2f}s"
            else:
                label = f"{int(val):,}"
            ax.text(j, i, label, ha="center", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_category_success(df: pd.DataFrame, output_dir: str) -> None:
    cat = (
        df.groupby(["system_label", "agent", "category"], dropna=False)["success"]
        .mean()
        .reset_index()
    )
    cat["success_rate"] = cat["success"] * 100
    cat["series"] = cat["system_label"] + " | " + cat["agent"]

    categories = sorted(cat["category"].unique())
    series = sorted(cat["series"].unique())

    x = np.arange(len(categories))
    width = 0.8 / max(1, len(series))

    plt.figure(figsize=(18, 8))
    for idx, s in enumerate(series):
        sub = cat[cat["series"] == s].set_index("category").reindex(categories).fillna(0)
        vals = sub["success_rate"].values
        plt.bar(x + idx * width, vals, width=width, label=s)

    plt.xticks(x + width * (len(series) - 1) / 2, categories, rotation=30, ha="right")
    plt.ylabel("Taux de succès (%)", fontsize=12, fontweight="bold")
    plt.title("Taux de succès par catégorie, modèle et agent", fontsize=16, fontweight="bold")
    plt.ylim(0, 110)
    plt.grid(axis="y", alpha=0.3, linestyle="--")
    plt.legend(fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "v2_success_by_category_model_agent.png"), dpi=200, bbox_inches="tight")
    plt.close()


def plot_cost_per_task(df: pd.DataFrame, output_dir: str) -> None:
    df = df.copy()
    df["series"] = df["provider"] + " / " + df["model"] + " | " + df["agent"]
    pivot = df.pivot_table(index="series", columns="task_id", values="estimated_cost", aggfunc="sum").fillna(0).sort_index()
    plot_heatmap(pivot, "Heatmap du coût par tâche, modèle et agent", os.path.join(output_dir, "v2_cost_per_task_model_agent.png"), "usd")


def write_markdown_report(summary: pd.DataFrame, model_summary: pd.DataFrame, output_dir: str, source_json: str) -> None:
    with open(os.path.join(output_dir, "v2_report.md"), "w", encoding="utf-8") as f:
        f.write("# Rapport d'analyse v2\n\n")
        f.write(f"- Source : `{source_json}`\n")
        f.write(f"- Systèmes comparés : {len(summary)}\n\n")

        f.write("## Classement final\n\n")
        f.write("| Rang | Système | Succès (%) | Coût total | Temps moyen | Tokens totaux | Efficacité |\n")
        f.write("|---:|---|---:|---:|---:|---:|---:|\n")
        for _, row in summary.iterrows():
            f.write(
                f"| {int(row['rank_final'])} | {row['full_label']} | {row['success_rate']:.2f} | "
                f"${row['total_cost']:.4f} | {row['avg_time']:.2f}s | {int(row['total_tokens']):,} | {row['efficiency_score']:.4f} |\n"
            )

        f.write("\n## Résumé par modèle\n\n")
        f.write("| Modèle | Succès (%) | Coût total | Temps total | Tokens totaux |\n")
        f.write("|---|---:|---:|---:|---:|\n")
        for _, row in model_summary.iterrows():
            f.write(
                f"| {row['system_label']} | {row['success_rate']:.2f} | ${row['total_cost']:.4f} | "
                f"{row['total_time']:.2f}s | {int(row['total_tokens']):,} |\n"
            )


def main():
    if len(sys.argv) != 2:
        print("Usage: python analyze_results_v2.py results/benchmark_xxx.json")
        sys.exit(1)

    json_file = sys.argv[1]
    base_dir = os.path.dirname(json_file) or "."
    output_dir = os.path.join(base_dir, "analysis_v2")
    os.makedirs(output_dir, exist_ok=True)

    df = load_results(json_file)
    summary = build_summary(df)
    model_summary = build_model_summary(df)

    summary.to_csv(os.path.join(output_dir, "summary_by_model_agent.csv"), index=False, encoding="utf-8-sig")
    model_summary.to_csv(os.path.join(output_dir, "summary_by_model.csv"), index=False, encoding="utf-8-sig")
    df.to_csv(os.path.join(output_dir, "raw_results_flat.csv"), index=False, encoding="utf-8-sig")

    plot_bar(
        summary.sort_values(["success_rate", "efficiency_score"], ascending=[False, False]),
        "full_label", "success_rate",
        "Taux de succès par modèle et par agent", "Taux de succès (%)",
        os.path.join(output_dir, "v2_success_rate_by_model_agent.png"), "percent"
    )
    plot_bar(
        summary.sort_values("total_cost", ascending=False),
        "full_label", "total_cost",
        "Coût total par modèle et par agent", "Coût total (USD)",
        os.path.join(output_dir, "v2_total_cost_by_model_agent.png"), "usd"
    )
    plot_bar(
        summary.sort_values("total_tokens", ascending=False),
        "full_label", "total_tokens",
        "Consommation totale de tokens par modèle et par agent", "Tokens totaux",
        os.path.join(output_dir, "v2_total_tokens_by_model_agent.png"), "int"
    )
    plot_bar(
        summary.sort_values("avg_time", ascending=False),
        "full_label", "avg_time",
        "Temps moyen par tâche, par modèle et par agent", "Temps moyen par tâche (s)",
        os.path.join(output_dir, "v2_avg_time_by_model_agent.png"), "seconds"
    )
    plot_bar(
        summary.sort_values("efficiency_score", ascending=False),
        "full_label", "efficiency_score",
        "Score d'efficacité global par modèle et par agent", "Score d'efficacité",
        os.path.join(output_dir, "v2_efficiency_score_by_model_agent.png"), "float"
    )

    plot_heatmap(
        summary.pivot_table(index="agent", columns="system_label", values="success_rate", aggfunc="mean").fillna(0),
        "Heatmap du taux de succès par modèle et par agent",
        os.path.join(output_dir, "v2_heatmap_success_rate.png"),
        "percent"
    )
    plot_heatmap(
        summary.pivot_table(index="agent", columns="system_label", values="total_cost", aggfunc="mean").fillna(0),
        "Heatmap du coût total par modèle et par agent",
        os.path.join(output_dir, "v2_heatmap_total_cost.png"),
        "usd"
    )
    plot_heatmap(
        summary.pivot_table(index="agent", columns="system_label", values="avg_time", aggfunc="mean").fillna(0),
        "Heatmap du temps moyen par modèle et par agent",
        os.path.join(output_dir, "v2_heatmap_avg_time.png"),
        "seconds"
    )

    plot_category_success(df, output_dir)
    plot_cost_per_task(df, output_dir)

    save_table_image(
        summary[["rank_final", "full_label", "success_rate", "total_cost", "avg_time", "total_tokens", "efficiency_score"]],
        "Classement final des systèmes",
        os.path.join(output_dir, "v2_final_ranking_table.png"),
        nrows=len(summary)
    )
    save_table_image(
        model_summary[["system_label", "success_rate", "total_cost", "total_time", "total_tokens"]],
        "Résumé par modèle",
        os.path.join(output_dir, "v2_model_summary_table.png"),
        nrows=len(model_summary)
    )

    write_markdown_report(summary, model_summary, output_dir, json_file)

    print("ANALYSE V2 TERMINÉE")
    print(f"Source JSON      : {json_file}")
    print(f"Dossier de sortie: {os.path.abspath(output_dir)}")
    print("Fichiers générés :")
    for name in sorted(os.listdir(output_dir)):
        print(f" - {name}")


if __name__ == "__main__":
    main()
