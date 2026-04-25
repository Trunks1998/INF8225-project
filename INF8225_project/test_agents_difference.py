"""Petit script utilitaire pour comparer rapidement deux configurations.
Configure d'abord le .env puis exécute ce fichier pour faire un mini-smoke test.
"""

import os
import sys
sys.path.append(os.path.dirname(__file__))

from react_agent import run_agent_react
from tool_use_agent import run_agent_tool_use

PROMPT = "Calcule la moyenne des nombres 1, 2, 3, 4 et 5 puis affiche-la."

print("=" * 70)
print("SMOKE TEST AGENTS")
print("=" * 70)
print("\nToolUse:")
print(run_agent_tool_use(PROMPT, max_iterations=3))
print("\nReAct:")
print(run_agent_react(PROMPT, max_iterations=3))
