import json
import os
import re
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from benchmark.tasks import TASKS
except Exception:
    from tasks import TASKS

try:
    from Agents.tool_use_agent import run_agent_tool_use
except Exception:
    from tool_use_agent import run_agent_tool_use

try:
    from Agents.react_agent import run_agent_react
except Exception:
    from react_agent import run_agent_react

from llm_backends import get_benchmark_models, get_benchmark_providers
from utils import CostTracker

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CANDIDATES = [
    os.path.join(BASE_DIR, "data", "USA_Housing.csv"),
    os.path.join(BASE_DIR, "USA_Housing.csv"),
]


def resolve_data_path() -> Optional[str]:
    for candidate in DATA_CANDIDATES:
        if os.path.exists(candidate):
            return candidate
    return None


def load_dataset() -> Optional[pd.DataFrame]:
    data_path = resolve_data_path()
    if not data_path:
        print("⚠️ Dataset USA_Housing.csv introuvable.")
        return None
    df = pd.read_csv(data_path)
    print(f"✅ Dataset chargé : {df.shape[0]} lignes, {df.shape[1]} colonnes")
    return df


def inject_csv_data(prompt: str, dataset: Optional[pd.DataFrame]):
    if "USA_Housing.csv" not in prompt or dataset is None:
        return prompt

    needs_more_rows = any(kw in prompt.lower() for kw in [
        'régression', 'modèle', 'ml', 'corrélation', 'r²', 'pipeline',
        'outlier', 'quartile', 'tertile', 'statistiques'
    ])

    max_rows = min(50 if needs_more_rows else 10, len(dataset))
    csv_sample = dataset.head(max_rows).to_csv(index=False)

    code_template = f'''import pandas as pd\nfrom io import StringIO\n\ncsv_data = """\n{csv_sample}\n"""\ndf = pd.read_csv(StringIO(csv_data))\n'''

    return f'''Voici les données du fichier USA_Housing.csv (échantillon de {max_rows} lignes sur {len(dataset)}) :

Dataset complet : {len(dataset)} lignes, {len(dataset.columns)} colonnes
Colonnes : {', '.join(dataset.columns)}

**IMPORTANT** :
1. N'utilise PAS pd.read_csv('USA_Housing.csv') car le fichier n'est pas accessible.
2. Chaque bloc de code s'exécute dans un processus isolé - les variables ne persistent PAS.
3. Écris TOUT ton code (imports + chargement + traitement + affichage) dans UN SEUL bloc complet.
4. Sois concis et évite les explications longues.

À la place, utilise ce code pour charger les données :

```python
{code_template}
```

---

**Tâche à accomplir** :
{prompt}

**RAPPEL** : Écris un SEUL bloc de code Python contenant TOUT.
'''



def validate_output(output: str, expected, validation_type: str) -> bool:
    import re

    output_clean = output.strip().lower()

    if validation_type == "exact_match":
        return output_clean == str(expected).strip().lower()

    if validation_type == "keyword":
        return str(expected).strip().lower() in output_clean

    if validation_type == "numeric":
        try:
            numbers = re.findall(r'-?\d+\.?\d*', output)
            expected_num = float(expected)

            tolerance = abs(expected_num) * 0.05   # ±5%

            return any(
                abs(float(n) - expected_num) <= tolerance
                for n in numbers
            )
        except Exception:
            return False

    if validation_type == "numeric_list":
        try:
            numbers = [float(x) for x in re.findall(r'-?\d+\.?\d*', output)]

            for exp in expected:
                tolerance = abs(exp) * 0.05
                if not any(abs(n - exp) <= tolerance for n in numbers):
                    return False

            return True
        except Exception:
            return False

    if validation_type == "stats_triplet":
        try:
            numbers = [float(x) for x in re.findall(r'-?\d+\.?\d*', output)]

            for exp in expected:
                tolerance = abs(exp) * 0.05
                if not any(abs(n - exp) <= tolerance for n in numbers):
                    return False

            return True
        except Exception:
            return False

    if validation_type == "keyword_list":
        return all(
            str(item).strip().lower() in output_clean
            for item in expected
        )

    if validation_type == "category_counts":
        try:
            for label, exp_count in expected.items():
                if label.lower() not in output_clean:
                    return False

                tolerance = max(1, exp_count * 0.05)

                nums = re.findall(r'-?\d+', output)
                nums = [int(x) for x in nums]

                if not any(abs(n - exp_count) <= tolerance for n in nums):
                    return False

            return True
        except Exception:
            return False

    return False


def run_experiment(agent_func, agent_name: str, task: Dict, dataset=None, provider: str = "anthropic", model: Optional[str] = None):
    enriched_prompt = inject_csv_data(task["prompt"], dataset)
    tracker = CostTracker()
    start_time = time.time()
    try:
        output = agent_func(enriched_prompt, tracker=tracker, provider=provider, model=model, max_iterations=3)
        success = validate_output(output, task.get("expected_output"), task.get("validation_type", "free"))
        error = None
    except Exception as e:
        output = f"EXCEPTION: {str(e)}"
        success = False
        error = type(e).__name__
    elapsed = time.time() - start_time
    summary = tracker.get_summary()
    return {
        "provider": provider,
        "model": model,
        "agent": agent_name,
        "task_id": task["id"],
        "task_name": task["name"],
        "category": task["category"],
        "success": success,
        "output": output[:1200],
        "expected": task.get("expected_output"),
        "validation_type": task.get("validation_type", "free"),
        "time_sec": round(elapsed, 2),
        "error": error,
        "input_tokens": summary["input_tokens"],
        "output_tokens": summary["output_tokens"],
        "total_tokens": summary["total_tokens"],
        "estimated_cost": summary["estimated_cost"],
    }


def main():
    print("\n" + "=" * 70)
    print("🚀 BENCHMARK DES AGENTS - USA HOUSING DATASET")
    print("=" * 70)

    df = load_dataset()
    if df is None:
        print("\n❌ Impossible de continuer sans le dataset.")
        return

    providers = get_benchmark_providers()
    all_results: List[Dict] = []
    agents = [
        (run_agent_tool_use, "ToolUse"),
        (run_agent_react, "ReAct"),
    ]

    for provider in providers:
        models = get_benchmark_models(provider)
        for model in models:
            print(f"\n{'=' * 70}")
            print(f"🔌 Provider : {provider} | 🧠 Modèle : {model}")
            print(f"{'=' * 70}")
            for agent_func, agent_name in agents:
                print(f"\n🤖 Agent : {agent_name}")
                print("-" * 70)
                for task in TASKS:
                    print(f"📋 Tâche {task['id']}/{len(TASKS)} : {task['name']} ({task['category']})")
                    res = run_experiment(agent_func, agent_name, task, df, provider=provider, model=model)
                    all_results.append(res)
                    status = "✅" if res['success'] else "❌"
                    print(f"{status} Succès: {res['success']} | Temps: {res['time_sec']}s | Coût: ${res['estimated_cost']:.6f} \n")

    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = f"results/benchmark_{timestamp}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 70}")
    print(f"📁 Résultats sauvegardés : {out_file}")
    print(f"{'=' * 70}")
    print("\nRésumé par provider/modèle/agent :")

    grouped = {}
    for row in all_results:
        key = (row["provider"], row["model"], row["agent"])
        grouped.setdefault(key, []).append(row)

    for (provider, model, agent), rows in grouped.items():
        success_count = sum(1 for r in rows if r["success"])
        total_cost = sum(r["estimated_cost"] for r in rows)
        total_time = sum(r["time_sec"] for r in rows)
        total_tokens = sum(r["total_tokens"] for r in rows)
        print(f"\n{provider}/{model} - {agent}")
        print(f"   Succès : {success_count}/{len(rows)} ({success_count / len(rows) * 100:.1f}%)")
        print(f"   Coût total : ${total_cost:.4f}")
        print(f"   Temps total : {total_time:.1f}s")
        print(f"   Tokens total : {total_tokens:,}")

    print("\n" + "=" * 70)
    print("✅ Benchmark terminé !")
    print(f"   python analyze_results.py {out_file}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
