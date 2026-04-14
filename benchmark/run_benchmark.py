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

**IMPORTANT** : N'utilise PAS pd.read_csv('USA_Housing.csv') car le fichier n'est pas accessible.
À la place, utilise ce code pour charger les données :
```python