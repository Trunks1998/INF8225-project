# Agents/react_agent.py
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import re
from dotenv import load_dotenv
import anthropic
from sandbox import execute_python_code

load_dotenv()
client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

REACT_PROMPT = """Tu es un agent capable d'exécuter du code Python.

⚠️ RÈGLE CRITIQUE ⚠️
Chaque bloc de code s'exécute dans un processus Python ISOLÉ.
Les variables, imports, et données NE PERSISTENT PAS entre les exécutions.

Pour accomplir ta tâche:
1. Raisonne d'abord (explique ton approche)
2. Écris UN SEUL bloc ```python``` contenant TOUT:
   - TOUS les imports nécessaires (pandas, numpy, etc.)
   - Le chargement COMPLET des données (utilise le code fourni dans le prompt)
   - Ton traitement complet
   - L'affichage du résultat final

Ne suppose JAMAIS qu'une variable existe. Chaque bloc ```python``` doit être AUTONOME et COMPLET.

Si ton code échoue, réécris TOUT le code dans un nouveau bloc (ne te fie pas aux variables des blocs précédents)."""

def run_agent_react(initial_prompt: str, max_iterations=5, tracker=None):
    """Agent ReAct avec gestion du contexte non-persistant"""

    messages = [
        {"role": "user", "content": REACT_PROMPT + "\n\nTâche : " + initial_prompt}
    ]

    for iteration in range(max_iterations):
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2048,  # ✅ Augmenté
            messages=messages
        )

        if tracker:
            tracker.add_usage(response, model="claude-sonnet-4")

        assistant_message = response.content[0].text
        print(f"\n[ReAct - Itération {iteration + 1}] Réponse de l'agent :")
        print("-" * 60)
        print(assistant_message[:800] + ("..." if len(assistant_message) > 800 else ""))
        print("-" * 60)

        code_blocks = re.findall(r"```[Pp]ython\s*\n(.*?)```", assistant_message, re.DOTALL)

        if code_blocks:
            code = code_blocks[0].strip()
            print(f"\n[ReAct] Exécution du code ({len(code)} caractères)...")
            result = execute_python_code(code)
            print(f"[Résultat] :\n{result}\n")

            messages.append({"role": "assistant", "content": assistant_message})
            messages.append({
                "role": "user",
                "content": f"Résultat de l'exécution :\n{result}\n\nSi le résultat est correct, donne la réponse finale. Sinon, corrige en écrivant un nouveau bloc de code COMPLET (n'oublie pas les imports et le chargement des données)."
            })
        else:
            return assistant_message

    return "Nombre max d'itérations atteint sans solution"

if __name__ == "__main__":
    prompt = "Calcule la somme des entiers de 1 à 10 et affiche le résultat."
    print("\n" + "="*60)
    print("TEST AGENT REACT")
    print("="*60)
    result = run_agent_react(prompt)
    print("\n" + "="*60)
    print("RÉSULTAT FINAL :")
    print(result)
    print("="*60)