# analyze_failures.py
import json
import sys

if len(sys.argv) != 2:
    print("Usage: python analyze_failures.py results/benchmark_*.json")
    sys.exit(1)

with open(sys.argv[1], 'r') as f:
    data = json.load(f)

print("\n" + "="*70)
print("🔍 ANALYSE DES ÉCHECS")
print("="*70)

failures = [r for r in data if not r['success']]

for fail in failures:
    print(f"\n❌ Tâche {fail['task_id']} : {fail['task_name']}")
    print(f"   Agent : {fail['agent']}")
    print(f"   Catégorie : {fail['category']}")
    print(f"   Sortie : {fail['output'][:300]}...")
    print(f"   Erreur : {fail.get('error', 'N/A')}")