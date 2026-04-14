# Agents/tool_use_agent.py
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from dotenv import load_dotenv
import anthropic
from sandbox import execute_python_code

load_dotenv()
client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

tools = [
    {
        "name": "execute_code",
        "description": "Exécute du code Python et retourne la sortie. IMPORTANT: Chaque exécution se fait dans un processus isolé - les variables ne persistent pas entre les appels. Écris TOUT le code nécessaire (imports, chargement des données, traitement, affichage) dans UN SEUL bloc complet.",
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Code Python COMPLET à exécuter (avec tous les imports et chargement de données nécessaires)"
                }
            },
            "required": ["code"]
        }
    }
]

def run_agent_tool_use(prompt: str, max_iterations=5, tracker=None):
    """Agent Tool Use avec gestion du contexte non-persistant"""

    # ✅ Instruction système explicite
    system_message = """RÈGLE CRITIQUE: Chaque appel à execute_code s'exécute dans un processus Python ISOLÉ. 
Les variables, imports, et données ne persistent PAS entre les appels.

Tu DOIS inclure dans CHAQUE appel d'outil:
1. TOUS les imports nécessaires
2. Le chargement COMPLET des données (utilise le code fourni dans le prompt)
3. Ton traitement
4. L'affichage du résultat final

Ne suppose JAMAIS qu'une variable existe déjà. Chaque bloc de code doit être AUTONOME et COMPLET."""

    messages = [
        {"role": "user", "content": f"{system_message}\n\n{prompt}"}
    ]

    for iteration in range(max_iterations):
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=4096,  # ✅ CHANGEMENT : Augmenté de 2048 à 4096
            messages=messages,
            tools=tools,
            tool_choice={"type": "auto"}
        )

        if tracker:
            tracker.add_usage(response, model="claude-sonnet-4")

        tool_use_blocks = [block for block in response.content if block.type == "tool_use"]

        if not tool_use_blocks:
            text_blocks = [block.text for block in response.content if hasattr(block, 'text')]
            return "\n".join(text_blocks) if text_blocks else "Aucune réponse"

        messages.append({"role": "assistant", "content": response.content})

        tool_results = []
        for block in tool_use_blocks:
            if block.name == "execute_code":
                code = block.input.get("code", "")
                print(f"\n[Tool Use - Itération {iteration + 1}] Exécution du code :")
                print("-" * 60)
                print(code[:500] + ("..." if len(code) > 500 else ""))
                print("-" * 60)

                result = execute_python_code(code)
                print(f"[Résultat] :\n{result}\n")

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result
                })

        messages.append({"role": "user", "content": tool_results})

    return "Nombre max d'itérations atteint sans solution"

if __name__ == "__main__":
    prompt = "Calcule la somme des entiers de 1 à 10 et affiche le résultat."
    print("\n" + "="*60)
    print("TEST AGENT TOOL USE")
    print("="*60)
    result = run_agent_tool_use(prompt)
    print("\n" + "="*60)
    print("RÉSULTAT FINAL :")
    print(result)
    print("="*60)