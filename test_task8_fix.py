# test_task8_fix.py
import sys
import os
sys.path.append(os.path.dirname(__file__))

import pandas as pd
from Agents.tool_use_agent import run_agent_tool_use
from Agents.react_agent import run_agent_react
from benchmark.run_full_benchmark import inject_csv_data
from utils import CostTracker
import time

df = pd.read_csv("data/USA_Housing.csv")

task = {
    "id": 8,
    "name": "Catégorisation du prix (quartiles)",
    "prompt": "Charge USA_Housing.csv. Crée une colonne 'Price_Category' avec les valeurs 'Bas', 'Moyen', 'Haut' selon les tertiles du prix (3 groupes égaux). Affiche le nombre de maisons dans chaque catégorie."
}

prompt = inject_csv_data(task["prompt"], df)

print("\n" + "="*70)
print("🧪 EXPÉRIENCE : TÂCHE 8 AVEC MAX_TOKENS OPTIMISÉ")
print("="*70)
print("\nObjectif : Prouver que ToolUse peut réussir à 100% avec max_tokens=4096")
print("Tâche : Catégorisation par tertiles de prix")
print("="*70)

# Test ToolUse (AVANT : avait échoué avec max_tokens=2048)
print("\n🤖 Agent : ToolUse (max_tokens=4096)")
print("-"*70)
tracker_tool = CostTracker()
start_time = time.time()

result_tool = run_agent_tool_use(prompt, max_iterations=5, tracker=tracker_tool)

elapsed_tool = time.time() - start_time
summary_tool = tracker_tool.get_summary()

print("\n" + "="*70)
print("📊 RÉSULTAT TOOLUSE")
print("="*70)
print(f"✅ Succès : {'OUI' if 'Bas' in result_tool or 'Moyen' in result_tool else 'NON'}")
print(f"⏱️  Temps : {elapsed_tool:.2f}s")
print(f"🔢 Tokens : {summary_tool['total_tokens']:,}")
print(f"💰 Coût : ${summary_tool['estimated_cost']:.4f}")
print(f"\n📝 Sortie (300 premiers caractères) :")
print(result_tool[:300] + ("..." if len(result_tool) > 300 else ""))

# Test ReAct (CONTRÔLE : avait réussi)
print("\n" + "="*70)
print("🤖 Agent : ReAct (max_tokens=2048, référence)")
print("-"*70)
tracker_react = CostTracker()
start_time = time.time()

result_react = run_agent_react(prompt, max_iterations=5, tracker=tracker_react)

elapsed_react = time.time() - start_time
summary_react = tracker_react.get_summary()

print("\n" + "="*70)
print("📊 RÉSULTAT REACT")
print("="*70)
print(f"✅ Succès : {'OUI' if 'Bas' in result_react or 'Moyen' in result_react else 'NON'}")
print(f"⏱️  Temps : {elapsed_react:.2f}s")
print(f"🔢 Tokens : {summary_react['total_tokens']:,}")
print(f"💰 Coût : ${summary_react['estimated_cost']:.4f}")
print(f"\n📝 Sortie (300 premiers caractères) :")
print(result_react[:300] + ("..." if len(result_react) > 300 else ""))

# Comparaison
print("\n" + "="*70)
print("📊 COMPARAISON")
print("="*70)
print(f"{'Métrique':<20} {'ToolUse':<20} {'ReAct':<20} {'Delta'}")
print("-"*70)
print(f"{'Temps':<20} {elapsed_tool:>18.2f}s {elapsed_react:>18.2f}s {elapsed_tool-elapsed_react:>+8.2f}s")
print(f"{'Tokens':<20} {summary_tool['total_tokens']:>18,} {summary_react['total_tokens']:>18,} {summary_tool['total_tokens']-summary_react['total_tokens']:>+8,}")
print(f"{'Coût':<20} ${summary_tool['estimated_cost']:>17.4f} ${summary_react['estimated_cost']:>17.4f} ${summary_tool['estimated_cost']-summary_react['estimated_cost']:>+7.4f}")

total_cost = summary_tool['estimated_cost'] + summary_react['estimated_cost']
print("\n" + "="*70)
print(f"💰 COÛT TOTAL DE L'EXPÉRIENCE : ${total_cost:.4f}")
print("="*70)

# Sauvegarde des résultats
import json
from datetime import datetime

results = {
    "experiment": "task8_max_tokens_optimization",
    "date": datetime.now().isoformat(),
    "tooluse": {
        "max_tokens": 4096,
        "success": 'Bas' in result_tool or 'Moyen' in result_tool,
        "time_sec": elapsed_tool,
        "tokens": summary_tool['total_tokens'],
        "cost": summary_tool['estimated_cost'],
        "output": result_tool
    },
    "react": {
        "max_tokens": 2048,
        "success": 'Bas' in result_react or 'Moyen' in result_react,
        "time_sec": elapsed_react,
        "tokens": summary_react['total_tokens'],
        "cost": summary_react['estimated_cost'],
        "output": result_react
    },
    "total_cost": total_cost
}

os.makedirs("results", exist_ok=True)
output_file = f"results/task8_optimization_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\n✅ Résultats sauvegardés : {output_file}")