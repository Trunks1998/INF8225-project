# benchmark/run_full_benchmark.py

import sys
import os
import json
import time
import pandas as pd
import re
from datetime import datetime

# Ajouter la racine du projet
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from Agents.tool_use_agent import run_agent_tool_use
from Agents.react_agent import run_agent_react
from utils import CostTracker
from benchmark.tasks import TASKS

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "USA_Housing.csv")

def load_dataset():
    """Charge le dataset USA_Housing.csv"""
    if not os.path.exists(DATA_PATH):
        print(f"⚠️ Fichier {DATA_PATH} introuvable.")
        print("Télécharge-le depuis : https://raw.githubusercontent.com/28Zaaky/USA_Housing_linear_regression/main/USA_Housing.csv")
        return None
    df = pd.read_csv(DATA_PATH)
    print(f"✅ Dataset chargé : {df.shape[0]} lignes, {df.shape[1]} colonnes")
    return df

def inject_csv_data(prompt: str, dataset):
    """
    Injecte les données CSV dans le prompt de manière optimale.

    Stratégie :
    - Tâches simples : 20 lignes (économise les tokens)
    - Tâches ML : 200 lignes (meilleure précision)
    """
    if "USA_Housing.csv" not in prompt or dataset is None:
        return prompt

    # Détection des tâches ML/Stats qui nécessitent plus de données
    needs_full_data = any(kw in prompt.lower() for kw in [
        'régression', 'modèle', 'ml', 'corrélation', 'r²', 'pipeline',
        'outlier', 'quartile', 'tertile', 'statistiques'
    ])

    max_rows = min(200 if needs_full_data else 20, len(dataset))
    csv_sample = dataset.head(max_rows).to_csv(index=False)

    # Template de code pour charger les données
    code_template = f'''import pandas as pd
from io import StringIO

csv_data = """
{csv_sample}
"""
df = pd.read_csv(StringIO(csv_data))
'''

    # Construction du prompt enrichi
    injection = f'''Voici les données du fichier USA_Housing.csv (échantillon de {max_rows} lignes sur {len(dataset)}) :

Dataset complet : {len(dataset)} lignes, {len(dataset.columns)} colonnes
Colonnes : {', '.join(dataset.columns)}

**IMPORTANT** : 
1. N'utilise PAS pd.read_csv('USA_Housing.csv') car le fichier n'est pas accessible.
2. Chaque bloc de code s'exécute dans un processus isolé - les variables ne persistent PAS.
3. Écris TOUT ton code (imports + chargement + traitement + affichage) dans UN SEUL bloc complet.

À la place, utilise ce code pour charger les données :

```python
{code_template}
```

---

**Tâche à accomplir** :
{prompt}

**RAPPEL** : Écris un SEUL bloc de code Python contenant TOUT (imports, chargement CSV ci-dessus, ton traitement, et l'affichage du résultat).
'''

    return injection

def validate_output(output: str, expected, validation_type: str) -> bool:
    """
    Valide la sortie de l'agent selon le type de validation.

    Types :
    - exact_match : La sortie contient exactement la chaîne attendue
    - numeric : La sortie contient un nombre proche de l'attendu (tolérance 0.01)
    - keyword : La sortie contient le mot-clé attendu (insensible à la casse)
    - free : Succès si pas d'erreur apparente
    """
    if expected is None:
        # Validation libre : succès si pas d'erreur
        return not any(err in output.lower() for err in ['error', 'erreur', 'traceback', 'exception'])

    output_clean = output.strip().lower()

    if validation_type == "exact_match":
        expected_clean = str(expected).strip().lower()
        return expected_clean in output_clean

    elif validation_type == "numeric":
        try:
            # Extraire tous les nombres de la sortie
            numbers = re.findall(r'-?\d+\.?\d*', output)
            expected_num = float(expected)
            return any(abs(float(n) - expected_num) < 0.01 for n in numbers)
        except (ValueError, TypeError):
            return False

    elif validation_type == "keyword":
        expected_clean = str(expected).strip().lower()
        return expected_clean in output_clean

    else:  # free
        return not any(err in output.lower() for err in ['error', 'erreur', 'traceback', 'exception'])

def run_experiment(agent_func, agent_name, task, dataset=None):
    """Exécute une tâche sur un agent et retourne les métriques."""
    original_prompt = task["prompt"]
    enriched_prompt = inject_csv_data(original_prompt, dataset)

    start_time = time.time()
    tracker = CostTracker()

    try:
        output = agent_func(enriched_prompt, tracker=tracker)
        success = validate_output(
            output,
            task.get("expected_output"),
            task.get("validation_type", "free")
        )
        error = None
    except Exception as e:
        output = f"EXCEPTION: {str(e)}"
        success = False
        error = type(e).__name__

    elapsed = time.time() - start_time
    summary = tracker.get_summary()

    return {
        "agent": agent_name,
        "task_id": task["id"],
        "task_name": task["name"],
        "category": task["category"],
        "success": success,
        "output": output[:1000],  # Tronquer pour le JSON
        "expected": task.get("expected_output"),
        "validation_type": task.get("validation_type", "free"),
        "time_sec": round(elapsed, 2),
        "error": error,
        "input_tokens": summary["input_tokens"],
        "output_tokens": summary["output_tokens"],
        "total_tokens": summary["total_tokens"],
        "estimated_cost": summary["estimated_cost"]
    }

def main():
    print("\n" + "="*70)
    print("🚀 BENCHMARK DES AGENTS - USA HOUSING DATASET")
    print("="*70)

    # Charger le dataset
    df = load_dataset()
    if df is None:
        print("\n❌ Impossible de continuer sans le dataset.")
        return

    all_results = []
    agents = [
        (run_agent_tool_use, "ToolUse"),
        (run_agent_react, "ReAct")
    ]

    for agent_func, agent_name in agents:
        print(f"\n{'='*70}")
        print(f"🤖 Agent : {agent_name}")
        print(f"{'='*70}")

        for task in TASKS:
            print(f"\n📋 Tâche {task['id']}/{len(TASKS)} : {task['name']} ({task['category']})")
            res = run_experiment(agent_func, agent_name, task, df)
            all_results.append(res)

            status = "✅" if res['success'] else "❌"
            print(f"{status} Succès: {res['success']} | Temps: {res['time_sec']}s | Coût: ${res['estimated_cost']:.6f}")

    # Sauvegarde des résultats
    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = f"results/benchmark_{timestamp}.json"

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*70}")
    print(f"📁 Résultats sauvegardés : {out_file}")
    print(f"{'='*70}")

    # Résumé final
    print("\n" + "="*70)
    print("📊 RÉSUMÉ FINAL")
    print("="*70)

    for agent_name in ["ToolUse", "ReAct"]:
        agent_results = [r for r in all_results if r["agent"] == agent_name]
        success_count = sum(1 for r in agent_results if r["success"])
        total_cost = sum(r["estimated_cost"] for r in agent_results)
        total_time = sum(r["time_sec"] for r in agent_results)
        total_tokens = sum(r["total_tokens"] for r in agent_results)

        print(f"\n🤖 {agent_name}:")
        print(f"   Succès : {success_count}/{len(agent_results)} ({success_count/len(agent_results)*100:.1f}%)")
        print(f"   Coût total : ${total_cost:.4f}")
        print(f"   Temps total : {total_time:.1f}s")
        print(f"   Tokens total : {total_tokens:,}")

    print("\n" + "="*70)
    print(f"✅ Benchmark terminé ! Analyse les résultats avec :")
    print(f"   python analyze_results.py {out_file}")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()