from utils import get_remaining_credits, summarize_local_results

remaining = get_remaining_credits()
if remaining is not None:
    print(f"✅ Crédits restants estimés : {remaining} $")
else:
    print("ℹ️ Aucune API admin n'est configurée dans ce projet.")
    summary = summarize_local_results()
    if summary:
        print(f"📁 Dernier benchmark local : {summary['latest_file']}")
        print(f"🧪 Expériences : {summary['experiments']}")
        print(f"🔢 Tokens : {summary['total_tokens']:,}")
        print(f"💰 Coût local cumulé de ce fichier : ${summary['total_cost']:.6f}")
    else:
        print("ℹ️ Aucun fichier de benchmark local trouvé dans results/.")
