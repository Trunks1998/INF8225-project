# test_task1.py
import sys
import os
sys.path.append(os.path.dirname(__file__))
import pandas as pd

from Agents.tool_use_agent import run_agent_tool_use
from benchmark.run_full_benchmark import inject_csv_data

# Charge le dataset
df = pd.read_csv("data/USA_Housing.csv")
print(f"✅ Dataset : {df.shape}")

# Tâche 1
prompt = "Charge les données du fichier USA_Housing.csv. Vérifie s'il y a des valeurs manquantes. Si oui, remplace-les par la médiane de la colonne. Affiche 'OK' si fait."

# Injecte le CSV
enriched = inject_csv_data(prompt, df)

print(f"\n{'='*70}")
print(f"PROMPT ENRICHI ({len(enriched)} caractères)")
print(f"{'='*70}")
print(enriched[:1500])
print(f"\n... [Reste: {len(enriched) - 1500} caractères]")
print(f"{'='*70}\n")

# Test avec ToolUse
print("Lancement de l'agent ToolUse...")
result = run_agent_tool_use(enriched, max_iterations=5)

print(f"\n{'='*70}")
print("RÉSULTAT FINAL")
print(f"{'='*70}")
print(result)