# analyze_failures.py
import json
import sys

if len(sys.argv) != 2:
    print("Usage: python analyze_failures.py results/benchmark_*.json")
    sys.exit(1)

with open(sys.argv[1], 'r', encoding='utf-8') as f:
    data = json.load(f)

print("\n" + "="*70)
print("🔍 ANALYSE DES ÉCHECS")
print("="*70)

failures = [r for r in data if not r['success']]

if not failures:
    print("\n✅ Aucun échec ! Tous les tests ont réussi.")
else:
    print(f"\n❌ {len(failures)} échecs détectés sur {len(data)} expériences\n")

    for fail in failures:
        print("─"*70)
        print(f"❌ Tâche {fail['task_id']} : {fail['task_name']}")
        print(f"   Agent       : {fail['agent']}")
        print(f"   Catégorie   : {fail['category']}")
        print(f"   Temps       : {fail['time_sec']}s")
        print(f"   Tokens      : {fail['total_tokens']}")
        print(f"   Coût        : ${fail['estimated_cost']:.6f}")
        print(f"   Erreur type : {fail.get('error', 'N/A')}")
        print(f"\n   Sortie (300 premiers caractères) :")
        print(f"   {fail['output'][:300]}...")
        print()

print("="*70)