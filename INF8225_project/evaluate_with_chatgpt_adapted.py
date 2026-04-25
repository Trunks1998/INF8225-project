import argparse
import importlib.util
import json
import os
from collections import defaultdict
from typing import Any, Dict, List

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEFAULT_MODEL = os.getenv("JUDGE_MODEL", "gpt-4.1-mini")
DEFAULT_MAX_OUTPUT_TOKENS = int(os.getenv("JUDGE_MAX_OUTPUT_TOKENS", "400"))


def load_tasks(tasks_path: str) -> Dict[int, Dict[str, Any]]:
    spec = importlib.util.spec_from_file_location("benchmark_tasks_module", tasks_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Impossible de charger le fichier tasks.py : {tasks_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not hasattr(module, "TASKS"):
        raise RuntimeError(f"Le fichier {tasks_path} ne contient pas de variable TASKS.")

    return {int(task["id"]): task for task in module.TASKS}


def load_benchmark(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise RuntimeError("Le fichier benchmark JSON doit contenir une liste.")
    return data


def build_messages(task: Dict[str, Any], entry: Dict[str, Any], truncate_output_chars: int = 3500):
    task_id = task["id"]
    prompt = task["prompt"]
    expected = task.get("expected_output")
    validation_type = task.get("validation_type", "unknown")
    agent_output = str(entry.get("output", ""))[:truncate_output_chars]
    provider = entry.get("provider", "unknown")
    model = entry.get("model", "unknown")
    agent = entry.get("agent", "unknown")
    original_success = entry.get("success", None)

    system = (
        "Tu es un juge LLM strict, impartial et cohérent. "
        "Tu évalues uniquement la qualité de la sortie finale d'un agent sur une tâche de data analysis. "
        "Tu dois tenir compte de la consigne, du format demandé, de la sortie attendue, "
        "et refuser les faux positifs. "
        "Une sortie qui contient seulement du code, une explication au lieu du résultat demandé, "
        "ou un message du type 'Nombre max d'itérations atteint sans solution' doit être sévèrement pénalisée. "
        "Tu dois répondre strictement en JSON conforme au schéma."
    )

    user = f"""
Voici les informations à juger.

=== MÉTADONNÉES ===
task_id: {task_id}
provider: {provider}
model: {model}
agent: {agent}
original_success_du_benchmark: {original_success}

=== TÂCHE ===
Nom: {task.get("name")}
Catégorie: {task.get("category")}
Prompt exact:
{prompt}

=== ATTENDU ===
validation_type: {validation_type}
expected_output: {json.dumps(expected, ensure_ascii=False)}

=== SORTIE DE L'AGENT ===
{agent_output}

=== INSTRUCTIONS D'ÉVALUATION ===
1. Détermine si la sortie répond réellement à la tâche.
2. Vérifie si le format demandé est respecté.
3. Vérifie si la sortie ressemble à une vraie réponse finale, et non à du code brut ou à une tentative inachevée.
4. Sois très strict avec les faux positifs.
5. Un texte vide, trop vague, ou non final doit échouer.

Donne:
- score: entier de 1 à 5
- verdict: "pass" ou "fail"
- confidence: entier de 1 à 5
- format_ok: booléen
- correctness_ok: booléen
- concise_reason: justification brève mais informative en français
- error_flags: liste éventuelle parmi:
  ["wrong_format", "contains_code_instead_of_answer", "incomplete", "incorrect_value", "hallucinated", "empty_or_non_informative"]

Rappels de calibration:
- 5 = correct, bien formaté, répond clairement à la tâche
- 4 = globalement correct, petite imperfection non bloquante
- 3 = partiellement correct ou ambigu
- 2 = principalement incorrect
- 1 = échec clair
""".strip()

    return system, user


def evaluate_entry(client: OpenAI, model: str, task: Dict[str, Any], entry: Dict[str, Any], max_output_tokens: int):
    system, user = build_messages(task, entry)

    response = client.chat.completions.create(
        model=model,
        temperature=0,
        max_completion_tokens=max_output_tokens,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "judge_result",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "score": {"type": "integer", "minimum": 1, "maximum": 5},
                        "verdict": {"type": "string", "enum": ["pass", "fail"]},
                        "confidence": {"type": "integer", "minimum": 1, "maximum": 5},
                        "format_ok": {"type": "boolean"},
                        "correctness_ok": {"type": "boolean"},
                        "concise_reason": {"type": "string"},
                        "error_flags": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": [
                                    "wrong_format",
                                    "contains_code_instead_of_answer",
                                    "incomplete",
                                    "incorrect_value",
                                    "hallucinated",
                                    "empty_or_non_informative"
                                ]
                            }
                        }
                    },
                    "required": [
                        "score",
                        "verdict",
                        "confidence",
                        "format_ok",
                        "correctness_ok",
                        "concise_reason",
                        "error_flags"
                    ],
                    "additionalProperties": False
                }
            }
        },
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    )

    raw = response.choices[0].message.content
    parsed = json.loads(raw)

    usage = getattr(response, "usage", None)
    usage_dict = {
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
    }

    return parsed, usage_dict


def summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_system = defaultdict(lambda: {
        "count": 0,
        "passes": 0,
        "avg_score_acc": 0.0,
        "judge_prompt_tokens": 0,
        "judge_completion_tokens": 0,
        "judge_total_tokens": 0
    })

    for row in results:
        key = f"{row['provider']}/{row['model']} - {row['agent']}"
        bucket = by_system[key]
        bucket["count"] += 1
        bucket["passes"] += 1 if row["judge_verdict"] == "pass" else 0
        bucket["avg_score_acc"] += row["judge_score"]
        bucket["judge_prompt_tokens"] += row["judge_usage"]["prompt_tokens"]
        bucket["judge_completion_tokens"] += row["judge_usage"]["completion_tokens"]
        bucket["judge_total_tokens"] += row["judge_usage"]["total_tokens"]

    out = {}
    for key, bucket in by_system.items():
        out[key] = {
            "count": bucket["count"],
            "passes": bucket["passes"],
            "pass_rate": round(100 * bucket["passes"] / max(1, bucket["count"]), 2),
            "avg_score": round(bucket["avg_score_acc"] / max(1, bucket["count"]), 3),
            "judge_prompt_tokens": bucket["judge_prompt_tokens"],
            "judge_completion_tokens": bucket["judge_completion_tokens"],
            "judge_total_tokens": bucket["judge_total_tokens"],
        }
    return out


def main():
    parser = argparse.ArgumentParser(description="LLM-as-a-Judge pour benchmark multi-modèles.")
    parser.add_argument("--benchmark-json", required=True, help="Chemin vers le JSON du benchmark.")
    parser.add_argument("--tasks-file", required=True, help="Chemin vers benchmark/tasks.py")
    parser.add_argument("--output-json", default="evaluations_llm_judge.json", help="Nom du fichier de sortie JSON.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Modèle juge OpenAI. Défaut: gpt-4.1-mini")
    parser.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS, help="Max tokens pour la réponse du juge.")
    parser.add_argument("--limit", type=int, default=None, help="Limiter le nombre d'entrées évaluées.")
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY manquant dans le fichier .env")

    client = OpenAI(api_key=api_key)
    tasks = load_tasks(args.tasks_file)
    data = load_benchmark(args.benchmark_json)

    if args.limit is not None:
        data = data[:args.limit]

    evaluations = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0

    for idx, entry in enumerate(data, start=1):
        task_id = int(entry["task_id"])
        task = tasks.get(task_id)
        if task is None:
            raise RuntimeError(f"Tâche introuvable dans tasks.py pour task_id={task_id}")

        label = f"{entry.get('provider','?')}/{entry.get('model','?')} - {entry.get('agent','?')} - tâche {task_id}"
        print(f"[{idx}/{len(data)}] Évaluation : {label}")

        judge, usage = evaluate_entry(
            client=client,
            model=args.model,
            task=task,
            entry=entry,
            max_output_tokens=args.max_output_tokens,
        )

        total_prompt_tokens += usage["prompt_tokens"]
        total_completion_tokens += usage["completion_tokens"]
        total_tokens += usage["total_tokens"]

        evaluations.append({
            "task_id": task_id,
            "task_name": task.get("name"),
            "category": task.get("category"),
            "provider": entry.get("provider"),
            "model": entry.get("model"),
            "agent": entry.get("agent"),
            "benchmark_success": entry.get("success"),
            "benchmark_expected": entry.get("expected"),
            "benchmark_validation_type": entry.get("validation_type"),
            "judge_model": args.model,
            "judge_score": judge["score"],
            "judge_verdict": judge["verdict"],
            "judge_confidence": judge["confidence"],
            "judge_format_ok": judge["format_ok"],
            "judge_correctness_ok": judge["correctness_ok"],
            "judge_reason": judge["concise_reason"],
            "judge_error_flags": judge["error_flags"],
            "judge_usage": usage,
            "agent_output_preview": str(entry.get("output", ""))[:300]
        })

    payload = {
        "metadata": {
            "judge_model": args.model,
            "benchmark_json": args.benchmark_json,
            "tasks_file": args.tasks_file,
            "evaluated_entries": len(evaluations),
            "judge_prompt_tokens": total_prompt_tokens,
            "judge_completion_tokens": total_completion_tokens,
            "judge_total_tokens": total_tokens,
            "recommended_interpretation": "À utiliser en complément du benchmark automatique, pas comme unique vérité terrain."
        },
        "summary_by_system": summarize(evaluations),
        "evaluations": evaluations,
    }

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Évaluation terminée : {args.output_json}")
    print(f"   Modèle juge           : {args.model}")
    print(f"   Entrées évaluées      : {len(evaluations)}")
    print(f"   Tokens prompt juge    : {total_prompt_tokens:,}")
    print(f"   Tokens completion juge: {total_completion_tokens:,}")
    print(f"   Tokens totaux juge    : {total_tokens:,}")


if __name__ == "__main__":
    main()
