import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
PROJECT_ROOT = os.path.dirname(CURRENT_DIR) if os.path.basename(CURRENT_DIR).lower() == "agents" else CURRENT_DIR
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from dotenv import load_dotenv
from openai import OpenAI
import anthropic

from sandbox import execute_python_code

load_dotenv()


def _get_provider(explicit_provider: Optional[str] = None) -> str:
    return (explicit_provider or os.getenv("LLM_PROVIDER", "anthropic")).strip().lower()


def _get_openai_tool_model(explicit_model: Optional[str] = None) -> str:
    return explicit_model or os.getenv("OPENAI_MODEL_TOOL") or os.getenv("OPENAI_MODEL") or "gpt-4.1"


def _get_anthropic_tool_model(explicit_model: Optional[str] = None) -> str:
    return explicit_model or os.getenv("ANTHROPIC_MODEL_TOOL") or os.getenv("ANTHROPIC_MODEL") or "claude-sonnet-4-6"


def _get_reasoning_effort() -> str:
    return os.getenv("OPENAI_REASONING_EFFORT", "medium").strip().lower()


def _is_gpt54_family(model: str) -> bool:
    return (model or "").strip().lower().startswith("gpt-5.4")


_openai_client: Optional[OpenAI] = None
_anthropic_client: Optional[anthropic.Anthropic] = None


def _get_openai_client() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY manquant dans le fichier .env")
        _openai_client = OpenAI(api_key=api_key)
    return _openai_client


def _get_anthropic_client() -> anthropic.Anthropic:
    global _anthropic_client
    if _anthropic_client is None:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY manquant dans le fichier .env")
        _anthropic_client = anthropic.Anthropic(api_key=api_key)
    return _anthropic_client


_OPENAI_PRICING = {
    "gpt-4.1": {"input": 2.00, "output": 8.00},
    "gpt-5.4": {"input": 2.50, "output": 15.00},
}


def _estimate_openai_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    family = "gpt-5.4" if _is_gpt54_family(model) else "gpt-4.1"
    price = _OPENAI_PRICING.get(family, _OPENAI_PRICING["gpt-4.1"])
    return (input_tokens / 1_000_000) * price["input"] + (output_tokens / 1_000_000) * price["output"]


def _safe_track_openai_usage(tracker: Any, model: str, usage: Any) -> None:
    if tracker is None or usage is None:
        return
    if hasattr(tracker, "add_openai_usage"):
        tracker.add_openai_usage(model, usage)
        return
    input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
    if hasattr(tracker, "total_input_tokens"):
        tracker.total_input_tokens += input_tokens
    if hasattr(tracker, "total_output_tokens"):
        tracker.total_output_tokens += output_tokens
    if hasattr(tracker, "total_cost"):
        tracker.total_cost += _estimate_openai_cost(model, input_tokens, output_tokens)


def _safe_track_anthropic_usage(tracker: Any, response: Any, model_hint: str = "claude-sonnet-4-6") -> None:
    if tracker is None:
        return
    if hasattr(tracker, "add_usage"):
        try:
            tracker.add_usage(response, model=model_hint)
        except Exception:
            pass


TOOLS_OPENAI_CHAT = [
    {
        "type": "function",
        "function": {
            "name": "execute_code",
            "description": (
                "Exécute du code Python et retourne la sortie. IMPORTANT: chaque exécution "
                "se fait dans un processus isolé; les variables ne persistent pas entre les appels. "
                "Écris TOUT le code nécessaire dans UN SEUL bloc complet."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Code Python COMPLET à exécuter"}
                },
                "required": ["code"]
            }
        }
    }
]

TOOLS_OPENAI_RESPONSES = [
    {
        "type": "function",
        "name": "execute_code",
        "description": (
            "Exécute du code Python et retourne la sortie. IMPORTANT: chaque exécution "
            "se fait dans un processus isolé; les variables ne persistent pas entre les appels. "
            "Écris TOUT le code nécessaire dans UN SEUL bloc complet."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Code Python COMPLET à exécuter"}
            },
            "required": ["code"]
        }
    }
]

TOOLS_ANTHROPIC = [
    {
        "name": "execute_code",
        "description": (
            "Exécute du code Python et retourne la sortie. IMPORTANT: chaque exécution se fait "
            "dans un processus isolé - les variables ne persistent pas entre les appels. "
            "Écris TOUT le code nécessaire dans UN SEUL bloc complet."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Code Python COMPLET à exécuter"}
            },
            "required": ["code"]
        }
    }
]

SYSTEM_MESSAGE = """RÈGLE CRITIQUE: Chaque appel à execute_code s'exécute dans un processus Python ISOLÉ.
Les variables, imports, et données ne persistent PAS entre les appels.

Tu DOIS inclure dans CHAQUE appel d'outil:
1. TOUS les imports nécessaires
2. Le chargement COMPLET des données
3. Ton traitement
4. L'affichage du résultat final

Ne suppose JAMAIS qu'une variable existe déjà. Chaque bloc de code doit être AUTONOME et COMPLET."""


def _run_openai_chat_tooluse(prompt: str, model: str, max_iterations: int = 3, tracker: Any = None) -> str:
    client = _get_openai_client()
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": prompt},
    ]

    for iteration in range(max_iterations):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS_OPENAI_CHAT,
            tool_choice="auto",
        )
        _safe_track_openai_usage(tracker, model, getattr(response, "usage", None))

        message = response.choices[0].message
        tool_calls = message.tool_calls or []

        if not tool_calls:
            return message.content or "Aucune réponse"

        assistant_msg: Dict[str, Any] = {"role": "assistant"}
        if message.content:
            assistant_msg["content"] = message.content
        assistant_msg["tool_calls"] = []

        for tc in tool_calls:
            assistant_msg["tool_calls"].append(
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
            )
        messages.append(assistant_msg)

        for tc in tool_calls:
            if tc.function.name != "execute_code":
                continue

            try:
                payload = json.loads(tc.function.arguments)
                code = payload.get("code", "")
            except Exception:
                code = ""

            print(f"\n[Tool Use - openai/{model} - Itération {iteration + 1}] Exécution du code :")
            print("-" * 60)
            print(code[:500] + ("..." if len(code) > 500 else ""))
            print("-" * 60)

            result = execute_python_code(code)
            print(f"[Résultat] :\n{result}\n")

            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

        time.sleep(1.0)

    return "Nombre max d'itérations atteint sans solution"


def _run_openai_responses_tooluse(prompt: str, model: str, max_iterations: int = 3, tracker: Any = None) -> str:
    client = _get_openai_client()
    effort = _get_reasoning_effort()

    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": prompt},
        ],
        tools=TOOLS_OPENAI_RESPONSES,
        reasoning={"effort": effort},
    )
    _safe_track_openai_usage(tracker, model, getattr(response, "usage", None))

    for iteration in range(max_iterations):
        function_calls = [item for item in response.output if getattr(item, "type", None) == "function_call"]

        if not function_calls:
            text = getattr(response, "output_text", None)
            return text.strip() if text else "Aucune réponse textuelle"

        followup_items: List[Dict[str, Any]] = []

        for fc in function_calls:
            try:
                arguments = fc.arguments
                payload = json.loads(arguments) if isinstance(arguments, str) else arguments
                code = payload.get("code", "")
            except Exception:
                code = ""

            print(f"\n[Tool Use - openai/{model} Responses - Itération {iteration + 1}] Exécution du code :")
            print("-" * 60)
            print(code[:500] + ("..." if len(code) > 500 else ""))
            print("-" * 60)

            result = execute_python_code(code)
            print(f"[Résultat] :\n{result}\n")

            followup_items.append({"type": "function_call_output", "call_id": fc.call_id, "output": result})

        response = client.responses.create(
            model=model,
            previous_response_id=response.id,
            input=followup_items,
            tools=TOOLS_OPENAI_RESPONSES,
            reasoning={"effort": effort},
        )
        _safe_track_openai_usage(tracker, model, getattr(response, "usage", None))
        time.sleep(1.0)

    text = getattr(response, "output_text", None)
    return text.strip() if text else "Nombre max d'itérations atteint sans solution"


def _run_anthropic_tooluse(prompt: str, model: str, max_iterations: int = 3, tracker: Any = None) -> str:
    client = _get_anthropic_client()
    messages: List[Dict[str, Any]] = [{"role": "user", "content": f"{SYSTEM_MESSAGE}\n\n{prompt}"}]

    for iteration in range(max_iterations):
        response = client.messages.create(
            model=model,
            max_tokens=4096,
            messages=messages,
            tools=TOOLS_ANTHROPIC,
        )
        _safe_track_anthropic_usage(tracker, response, model_hint=model)

        tool_use_blocks = [block for block in response.content if getattr(block, "type", None) == "tool_use"]

        if not tool_use_blocks:
            text_blocks = [block.text for block in response.content if hasattr(block, "text")]
            return "\n".join(text_blocks).strip() if text_blocks else "Aucune réponse"

        messages.append({"role": "assistant", "content": response.content})
        tool_results = []

        for block in tool_use_blocks:
            if block.name != "execute_code":
                continue

            code = block.input.get("code", "")
            print(f"\n[Tool Use - anthropic/{model} - Itération {iteration + 1}] Exécution du code :")
            print("-" * 60)
            print(code[:500] + ("..." if len(code) > 500 else ""))
            print("-" * 60)

            result = execute_python_code(code)
            print(f"[Résultat] :\n{result}\n")

            tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": result})

        messages.append({"role": "user", "content": tool_results})
        time.sleep(1.0)

    return "Nombre max d'itérations atteint sans solution"


def run_agent_tool_use(
    prompt: str,
    max_iterations: int = 3,
    tracker: Any = None,
    model: Optional[str] = None,
    provider: Optional[str] = None,
    **kwargs: Any,
) -> str:
    active_provider = _get_provider(provider)

    if active_provider == "anthropic":
        active_model = _get_anthropic_tool_model(model)
        return _run_anthropic_tooluse(prompt, active_model, max_iterations=max_iterations, tracker=tracker)

    if active_provider == "openai":
        active_model = _get_openai_tool_model(model)
        if _is_gpt54_family(active_model):
            return _run_openai_responses_tooluse(prompt, active_model, max_iterations=max_iterations, tracker=tracker)
        return _run_openai_chat_tooluse(prompt, active_model, max_iterations=max_iterations, tracker=tracker)

    raise ValueError(f"Provider non supporté : {active_provider}")


if __name__ == "__main__":
    demo_prompt = "Calcule la somme des entiers de 1 à 10 et affiche le résultat."
    print("\n" + "=" * 60)
    print("TEST AGENT TOOL USE")
    print("=" * 60)
    result = run_agent_tool_use(demo_prompt)
    print("\n" + "=" * 60)
    print("RÉSULTAT FINAL :")
    print(result)
    print("=" * 60)
