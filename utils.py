# utils.py
import os

def load_env_manually():
    """Charge le fichier .env manuellement"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    env_path = os.path.join(current_dir, '.env')

    if not os.path.exists(env_path):
        print(f"❌ Fichier .env introuvable à {env_path}")
        return

    with open(env_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if '=' in line:
                key, value = line.split('=', 1)
                os.environ[key.strip()] = value.strip()
    print(f"✅ .env chargé depuis {env_path}")

load_env_manually()

def estimate_cost(input_tokens, output_tokens, model="claude-sonnet-4"):
    """Estime le coût d'un appel API (tarifs avril 2026)"""
    pricing = {
        "claude-sonnet-4": {"input": 3.00, "output": 15.00},  # par million
        "claude-opus-4": {"input": 15.00, "output": 75.00},
        "claude-haiku-4": {"input": 0.80, "output": 4.00},
    }

    if model not in pricing:
        model = "claude-sonnet-4"

    cost_input = (input_tokens / 1_000_000) * pricing[model]["input"]
    cost_output = (output_tokens / 1_000_000) * pricing[model]["output"]

    return cost_input + cost_output

class CostTracker:
    """Tracker de coût local pour le benchmark"""
    def __init__(self):
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost = 0.0

    def add_usage(self, response, model="claude-sonnet-4"):
        """Ajoute l'usage d'une réponse API"""
        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens

        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens

        cost = estimate_cost(input_tokens, output_tokens, model)
        self.total_cost += cost

        return cost

    def get_summary(self):
        return {
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "estimated_cost": round(self.total_cost, 6)
        }