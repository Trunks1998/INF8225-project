# analyze_results.py
import json
import matplotlib.pyplot as plt
import numpy as np
import sys
import os
from collections import defaultdict
import json
import matplotlib.pyplot as plt
import numpy as np
import sys
import os
from collections import defaultdict

def load_results(json_file):
    """Charge les résultats du benchmark"""
    if not os.path.exists(json_file):
        print(f"❌ Fichier introuvable : {json_file}")
        sys.exit(1)

    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"✅ Résultats chargés : {len(data)} expériences")
    return data

def organize_data(data):
    """Organise les données par agent et catégorie"""
    agents_data = defaultdict(lambda: {
        'success': [],
        'cost': [],
        'time': [],
        'tokens': [],
        'tasks': []
    })

    categories_data = defaultdict(lambda: defaultdict(list))

    for r in data:
        agent = r['agent']
        agents_data[agent]['success'].append(r['success'])
        agents_data[agent]['cost'].append(r['estimated_cost'])
        agents_data[agent]['time'].append(r['time_sec'])
        agents_data[agent]['tokens'].append(r['total_tokens'])
        agents_data[agent]['tasks'].append(r['task_name'])

        cat = r['category']
        categories_data[agent][cat].append(r['success'])

    return agents_data, categories_data

def print_summary(agents_data):
    """Affiche un résumé textuel"""
    print("\n" + "="*70)
    print("📊 RÉSUMÉ DES RÉSULTATS")
    print("="*70)

    for agent, vals in agents_data.items():
        success_rate = sum(vals['success']) / len(vals['success']) * 100
        total_cost = sum(vals['cost'])
        total_time = sum(vals['time'])
        total_tokens = sum(vals['tokens'])
        avg_time = total_time / len(vals['time'])

        print(f"\n🤖 {agent}")
        print(f"   {'─'*60}")
        print(f"   ✅ Succès : {sum(vals['success'])}/{len(vals['success'])} ({success_rate:.1f}%)")
        print(f"   💰 Coût total : ${total_cost:.4f}")
        print(f"   ⏱️  Temps total : {total_time:.1f}s (moyenne : {avg_time:.1f}s/tâche)")
        print(f"   🔢 Tokens total : {total_tokens:,}")

    print("\n" + "="*70)

def plot_success_rate(agents_data, output_dir="results"):
    """Graphique 1 : Taux de succès par agent"""
    plt.figure(figsize=(10, 6))

    labels = list(agents_data.keys())
    success_rates = [
        sum(agents_data[a]['success']) / len(agents_data[a]['success']) * 100
        for a in labels
    ]

    colors = ['#3498db', '#e74c3c']  # Bleu et rouge
    bars = plt.bar(labels, success_rates, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

    plt.ylabel('Taux de succès (%)', fontsize=12, fontweight='bold')
    plt.title('Comparaison du taux de succès par agent', fontsize=14, fontweight='bold')
    plt.ylim(0, 110)
    plt.grid(axis='y', alpha=0.3, linestyle='--')

    # Annotations
    for bar, rate in zip(bars, success_rates):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, height + 2,
                 f'{rate:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'success_rate.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ Graphique sauvegardé : {output_path}")

def plot_total_cost(agents_data, output_dir="results"):
    """Graphique 2 : Coût total par agent"""
    plt.figure(figsize=(10, 6))

    labels = list(agents_data.keys())
    costs = [sum(agents_data[a]['cost']) for a in labels]

    colors = ['#3498db', '#e74c3c']
    bars = plt.bar(labels, costs, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

    plt.ylabel('Coût total (USD)', fontsize=12, fontweight='bold')
    plt.title('Coût total des appels API par agent', fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3, linestyle='--')

    # Annotations
    for bar, cost in zip(bars, costs):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, height + 0.01 * max(costs),
                 f'${cost:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'total_cost.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ Graphique sauvegardé : {output_path}")

def plot_execution_time(agents_data, output_dir="results"):
    """Graphique 3 : Distribution des temps d'exécution"""
    plt.figure(figsize=(10, 6))

    labels = list(agents_data.keys())
    time_data = [agents_data[a]['time'] for a in labels]

    bp = plt.boxplot(time_data, labels=labels, patch_artist=True, widths=0.6)

    colors = ['#3498db', '#e74c3c']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    for whisker in bp['whiskers']:
        whisker.set(linewidth=1.5)
    for cap in bp['caps']:
        cap.set(linewidth=1.5)
    for median in bp['medians']:
        median.set(color='black', linewidth=2)

    plt.ylabel('Temps d\'exécution (secondes)', fontsize=12, fontweight='bold')
    plt.title('Distribution des temps d\'exécution par agent', fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'execution_time.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ Graphique sauvegardé : {output_path}")

def plot_success_by_category(data, categories_data, output_dir="results"):
    """Graphique 4 : Taux de succès par catégorie"""
    categories_list = sorted(set(r['category'] for r in data))
    labels = sorted(set(r['agent'] for r in data))

    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(categories_list))
    width = 0.35

    colors = ['#3498db', '#e74c3c']

    for i, (agent, color) in enumerate(zip(labels, colors)):
        cat_success = []
        for cat in categories_list:
            successes = categories_data[agent].get(cat, [])
            rate = sum(successes) / len(successes) * 100 if successes else 0
            cat_success.append(rate)

        bars = ax.bar(x + i*width, cat_success, width, label=agent,
                      color=color, alpha=0.8, edgecolor='black', linewidth=1)

        # Annotations
        for bar, rate in zip(bars, cat_success):
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width()/2, height + 2,
                        f'{rate:.0f}%', ha='center', va='bottom', fontsize=9)

    ax.set_ylabel('Taux de succès (%)', fontsize=12, fontweight='bold')
    ax.set_title('Taux de succès par catégorie de tâche', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width/2)
    ax.set_xticklabels(categories_list, rotation=45, ha='right', fontsize=10)
    ax.legend(fontsize=11, loc='upper right')
    ax.set_ylim(0, 110)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'success_by_category.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ Graphique sauvegardé : {output_path}")

def plot_cost_per_task(data, output_dir="results"):
    """Graphique 5 : Heatmap du coût par tâche"""
    labels = sorted(set(r['agent'] for r in data))
    task_ids = sorted(set(r['task_id'] for r in data))
    task_names = [f"T{tid}" for tid in task_ids]

    # Construire la matrice de coûts
    cost_matrix = []
    for agent in labels:
        agent_costs = []
        for tid in task_ids:
            matching = [r for r in data if r['agent'] == agent and r['task_id'] == tid]
            agent_costs.append(matching[0]['estimated_cost'] if matching else 0)
        cost_matrix.append(agent_costs)

    plt.figure(figsize=(16, 5))
    im = plt.imshow(cost_matrix, aspect='auto', cmap='YlOrRd', interpolation='nearest')

    cbar = plt.colorbar(im, label='Coût (USD)')
    cbar.ax.tick_params(labelsize=10)

    plt.xticks(range(len(task_names)), task_names, rotation=45, ha='right', fontsize=9)
    plt.yticks(range(len(labels)), labels, fontsize=11)
    plt.xlabel('Tâche', fontsize=12, fontweight='bold')
    plt.ylabel('Agent', fontsize=12, fontweight='bold')
    plt.title('Coût par tâche et par agent', fontsize=14, fontweight='bold')

    # Annotations dans les cellules
    for i in range(len(labels)):
        for j in range(len(task_names)):
            text = plt.text(j, i, f'${cost_matrix[i][j]:.4f}',
                            ha="center", va="center", color="black", fontsize=7)

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'cost_per_task.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ Graphique sauvegardé : {output_path}")

def plot_tokens_comparison(agents_data, output_dir="results"):
    """Graphique 6 : Comparaison du nombre de tokens"""
    plt.figure(figsize=(10, 6))

    labels = list(agents_data.keys())
    tokens = [sum(agents_data[a]['tokens']) for a in labels]

    colors = ['#3498db', '#e74c3c']
    bars = plt.bar(labels, tokens, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

    plt.ylabel('Nombre total de tokens', fontsize=12, fontweight='bold')
    plt.title('Consommation totale de tokens par agent', fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3, linestyle='--')

    # Annotations
    for bar, token_count in zip(bars, tokens):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, height + max(tokens)*0.02,
                 f'{token_count:,}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'tokens_comparison.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ Graphique sauvegardé : {output_path}")

def main():
    if len(sys.argv) != 2:
        print("Usage: python analyze_results.py results/benchmark_XXXXXX.json")
        sys.exit(1)

    json_file = sys.argv[1]
    output_dir = os.path.dirname(json_file)

    print("\n" + "="*70)
    print("📊 ANALYSE DES RÉSULTATS DU BENCHMARK")
    print("="*70)

    # Charger les données
    data = load_results(json_file)
    agents_data, categories_data = organize_data(data)

    # Afficher le résumé
    print_summary(agents_data)

    # Générer les graphiques
    print("\n📈 Génération des graphiques...")
    print("─"*70)

    plot_success_rate(agents_data, output_dir)
    plot_total_cost(agents_data, output_dir)
    plot_execution_time(agents_data, output_dir)
    plot_success_by_category(data, categories_data, output_dir)
    plot_cost_per_task(data, output_dir)
    plot_tokens_comparison(agents_data, output_dir)

    print("\n" + "="*70)
    print("✅ Analyse terminée ! Tous les graphiques sont dans :")
    print(f"   {os.path.abspath(output_dir)}/")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()