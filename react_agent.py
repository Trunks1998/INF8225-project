import os
import re
import sys
from typing import Optional, Tuple

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv

from sandbox import execute_python_code
from llm_backends import (
    SAFE_SLEEP_SECONDS,
    MAX_RETRIES,
    get_anthropic_client,
    get_default_provider,
    get_openai_client,
    get_provider_model,
    is_retryable_error,
    openai_extra_kwargs,
    parse_retry_wait_seconds,
    tracked_sleep,
    update_tracker_from_anthropic,
    update_tracker_from_openai,
)

load_dotenv()

REACT_PROMPT = """Tu es un agent capable d'exécuter du code Python.

⚠️ RÈGLE CRITIQUE ⚠️
Chaque bloc de code s'exécute dans un processus Python ISOLÉ.
Les variables, imports, et données NE PERSISTENT PAS entre les exécutions.

Pour accomplir ta tâche:
1. Raisonne brièvement.
2. Écris UN SEUL bloc ```python``` contenant TOUT:
   - TOUS les imports nécessaires
   - Le chargement COMPLET des données (utilise le code fourni dans le prompt)
   - Ton traitement complet
   - L'affichage du résultat final

Ne suppose JAMAIS qu'une variable existe.
Chaque bloc ```python``` doit être AUTONOME et COMPLET.

Si ton code échoue, réécris TOUT le code dans un nouveau bloc complet.
Si le résultat précédent est vide ou incorrect, corrige immédiatement.
"""


def _call_anthropic(messages, tracker=None, model: Optional[str] = None, max_tokens: int = 1600) -> Tuple[str, str]:
    model = model or get_provider_model("anthropic", "react")
    client = get_anthropic_client()

    for attempt in range(MAX_RETRIES + 1):
        try:
            response = client.messages.create(model=model, max_tokens=max_tokens, messages=messages)
            update_tracker_from_anthropic(response, tracker, model)
            text = "\n".join(block.text for block in response.content if hasattr(block, "text"))
            return text, model
        except Exception as e:
            if attempt < MAX_RETRIES and is_retryable_error(e):
                tracked_sleep(parse_retry_wait_seconds(e))
                continue
            raise


def _call_openai(messages, tracker=None, model: Optional[str] = None, max_tokens: int = 1600) -> Tuple[str, str]:
    model = model or get_provider_model("openai", "react")
    client = get_openai_client()
    kwargs = {
        "model": model,
        "messages": messages,
        "max_completion_tokens": max_tokens,
    }
    kwargs.update(openai_extra_kwargs(model))

    for attempt in range(MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(**kwargs)
            update_tracker_from_openai(response, tracker, model)
            message = response.choices[0].message
            return message.content or "", model
        except Exception as e:
            if attempt < MAX_RETRIES and is_retryable_error(e):
                tracked_sleep(parse_retry_wait_seconds(e))
                continue
            raise


def run_agent_react(initial_prompt: str, max_iterations: int = 3, tracker=None, provider: Optional[str] = None, model: Optional[str] = None):
    provider = (provider or get_default_provider()).lower()
    if provider not in {"anthropic", "openai"}:
        provider = "anthropic"

    system_prompt = REACT_PROMPT + f"\n\nRéponds en français."
    if provider == "openai":
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Tâche : " + initial_prompt},
        ]
    else:
        messages = [{"role": "user", "content": system_prompt + "\n\nTâche : " + initial_prompt}]

    for iteration in range(max_iterations):
        tracked_sleep(SAFE_SLEEP_SECONDS)
        if provider == "openai":
            assistant_message, active_model = _call_openai(messages, tracker=tracker, model=model)
        else:
            assistant_message, active_model = _call_anthropic(messages, tracker=tracker, model=model)

        print(f"\n[ReAct - {provider}/{active_model} - Itération {iteration + 1}] Réponse de l'agent :")
        print("-" * 60)
        preview = assistant_message[:800] + ("..." if len(assistant_message) > 800 else "")
        print(preview)
        print("-" * 60)

        code_blocks = re.findall(r"```[Pp]ython\s*\n(.*?)```", assistant_message, re.DOTALL)
        if not code_blocks:
            return assistant_message or "Aucune réponse textuelle"

        code = code_blocks[0].strip()
        print(f"\n[ReAct] Exécution du code ({len(code)} caractères)...")
        result = execute_python_code(code)
        print(f"[Résultat] :\n{result}\n")

        if provider == "openai":
            messages.append({"role": "assistant", "content": assistant_message})
            messages.append({
                "role": "user",
                "content": (
                    f"Résultat de l'exécution :\n{result}\n\n"
                    "Si le résultat est correct, donne uniquement la réponse finale. "
                    "Sinon, corrige en écrivant un nouveau bloc de code COMPLET."
                ),
            })
        else:
            messages.append({"role": "assistant", "content": assistant_message})
            messages.append({
                "role": "user",
                "content": (
                    f"Résultat de l'exécution :\n{result}\n\n"
                    "Si le résultat est correct, donne uniquement la réponse finale. "
                    "Sinon, corrige en écrivant un nouveau bloc de code COMPLET."
                ),
            })

        lowered = result.lower()
        if lowered.strip() and not any(err in lowered for err in ["traceback", "exception", "erreur d'exécution"]):
            if iteration >= 1:
                return result.strip()

    return "Nombre max d'itérations atteint sans solution"


if __name__ == "__main__":
    prompt = "Calcule la somme des entiers de 1 à 10 et affiche le résultat."
    print("\n" + "=" * 60)
    print("TEST AGENT REACT")
    print("=" * 60)
    result = run_agent_react(prompt)
    print("\n" + "=" * 60)
    print("RÉSULTAT FINAL :")
    print(result)
    print("=" * 60)
