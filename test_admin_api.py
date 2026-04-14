# test_admin_api.py
from utils import get_remaining_credits

total_cost = get_remaining_credits()
if total_cost is not None:
    print(f"✅ Coût total estimé sur les 7 derniers jours : {total_cost} $")
else:
    print("❌ La récupération des données a échoué.")