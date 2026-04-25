import os
import sys

import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from benchmark.run_full_benchmark import inject_csv_data
except Exception:
    from run_full_benchmark import inject_csv_data

try:
    from Agents.tool_use_agent import run_agent_tool_use
except Exception:
    from tool_use_agent import run_agent_tool_use


def main():
    data_path = os.path.join("data", "USA_Housing.csv")
    if not os.path.exists(data_path):
        data_path = "USA_Housing.csv"
    df = pd.read_csv(data_path)
    print(f"✅ Dataset : {df.shape}")

    prompt = "Charge les données du fichier USA_Housing.csv. Vérifie s'il y a des valeurs manquantes. Si oui, remplace-les par la médiane de la colonne. Affiche 'OK' si fait."
    enriched = inject_csv_data(prompt, df)

    print(f"\n{'=' * 70}")
    print(f"PROMPT ENRICHI ({len(enriched)} caractères)")
    print(f"{'=' * 70}")
    print(enriched[:1200])
    print(f"\n... [Reste: {len(enriched) - 1200} caractères]")
    print(f"{'=' * 70}\n")

    print("Lancement de l'agent ToolUse...")
    result = run_agent_tool_use(enriched, max_iterations=3)

    print(f"\n{'=' * 70}")
    print("RÉSULTAT FINAL")
    print(f"{'=' * 70}")
    print(result)


if __name__ == "__main__":
    main()
