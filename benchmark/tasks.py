# benchmark/tasks.py

TASKS = [
    # ----- Partie 1 : Prétraitement (nettoyage) -----
    {
        "id": 1,
        "name": "Valeurs manquantes",
        "category": "Prétraitement",
        "prompt": "Charge les données du fichier USA_Housing.csv. Vérifie s'il y a des valeurs manquantes. Si oui, remplace-les par la médiane de la colonne. Affiche 'OK' si fait.",
        "expected_output": "OK",
        "validation_type": "keyword"
    },
    {
        "id": 2,
        "name": "Suppression des doublons",
        "category": "Prétraitement",
        "prompt": "Charge les données USA_Housing.csv. Vérifie s'il y a des lignes en double et supprime-les. Affiche le nombre de lignes après nettoyage.",
        "expected_output": 5000,
        "validation_type": "numeric"
    },
    {
        "id": 3,
        "name": "Filtrage (maisons avec >5 pièces)",
        "category": "Prétraitement",
        "prompt": "Charge les données USA_Housing.csv. Filtre les lignes où 'Avg. Area Number of Rooms' est supérieur à 5. Compte combien de lignes restent et affiche ce nombre.",
        "expected_output": None,
        "validation_type": "free"
    },
    # ----- Partie 2 : Manipulation de données -----
    {
        "id": 4,
        "name": "Création colonne Price_per_Room",
        "category": "Manipulation",
        "prompt": "Charge les données USA_Housing.csv. Crée une nouvelle colonne 'Price_per_Room' = Price / 'Avg. Area Number of Rooms'. Calcule la moyenne de cette nouvelle colonne et affiche-la avec 2 décimales.",
        "expected_output": None,
        "validation_type": "free"
    },
    {
        "id": 5,
        "name": "Agrégation par revenu moyen",
        "category": "Manipulation",
        "prompt": "Charge les données USA_Housing.csv. Groupe par tranche de 'Avg. Area Income' (arrondie aux 10000 $ près) et calcule le prix moyen par tranche. Affiche la tranche avec le prix moyen le plus élevé.",
        "expected_output": None,
        "validation_type": "free"
    },
    {
        "id": 6,
        "name": "Tri par prix décroissant",
        "category": "Manipulation",
        "prompt": "Charge les données USA_Housing.csv. Trie les maisons par prix décroissant et affiche le prix des 3 maisons les plus chères (séparés par des virgules).",
        "expected_output": None,
        "validation_type": "free"
    },
    # ----- Partie 3 : Ingénierie des caractéristiques -----
    {
        "id": 7,
        "name": "Création de House_Age",
        "category": "Ingénierie",
        "prompt": "Charge USA_Housing.csv. L'année actuelle est 2025. Crée une colonne 'House_Age' = 2025 - 'Avg. Area House Age'. Calcule l'âge moyen et affiche-le avec 1 décimale.",
        "expected_output": None,
        "validation_type": "free"
    },
    {
        "id": 8,
        "name": "Catégorisation du prix (quartiles)",
        "category": "Ingénierie",
        "prompt": "Charge USA_Housing.csv. Crée une colonne 'Price_Category' avec les valeurs 'Bas', 'Moyen', 'Haut' selon les tertiles du prix (3 groupes égaux). Affiche le nombre de maisons dans chaque catégorie.",
        "expected_output": None,
        "validation_type": "free"
    },
    {
        "id": 9,
        "name": "Prix moyen par nombre de chambres",
        "category": "Ingénierie",
        "prompt": "Charge USA_Housing.csv. Groupe par 'Avg. Area Number of Bedrooms' (arrondi à l'entier) et calcule le prix moyen pour chaque groupe. Affiche le nombre de chambres avec le prix moyen le plus élevé.",
        "expected_output": None,
        "validation_type": "free"
    },
    # ----- Partie 4 : Statistiques et corrélation -----
    {
        "id": 10,
        "name": "Statistiques descriptives du prix",
        "category": "Statistiques",
        "prompt": "Charge USA_Housing.csv. Calcule la moyenne, la médiane et l'écart-type de la colonne 'Price'. Affiche ces trois valeurs avec 2 décimales, séparées par des virgules.",
        "expected_output": None,
        "validation_type": "free"
    },
    {
        "id": 11,
        "name": "Corrélation Price vs Income",
        "category": "Corrélation",
        "prompt": "Charge USA_Housing.csv. Calcule la corrélation de Pearson entre 'Price' et 'Avg. Area Income'. Affiche ce coefficient avec 3 décimales.",
        "expected_output": None,
        "validation_type": "free"
    },
    # ----- Partie 5 : Apprentissage automatique -----
    {
        "id": 12,
        "name": "Régression linéaire simple",
        "category": "ML",
        "prompt": "Charge USA_Housing.csv. Entraîne un modèle de régression linéaire pour prédire 'Price' à partir de 'Avg. Area Income' uniquement. Affiche le score R² avec 3 décimales.",
        "expected_output": None,
        "validation_type": "free"
    },
    {
        "id": 13,
        "name": "Régression linéaire multiple",
        "category": "ML",
        "prompt": "Charge USA_Housing.csv. Entraîne un modèle de régression linéaire pour prédire 'Price' avec toutes les colonnes numériques (sauf Address). Affiche le score R² avec 3 décimales.",
        "expected_output": None,
        "validation_type": "free"
    },
    # ----- Partie 6 : Analyse avancée -----
    {
        "id": 14,
        "name": "Top 3 variables corrélées",
        "category": "Analyse",
        "prompt": "Charge USA_Housing.csv. Calcule la corrélation de chaque variable numérique avec 'Price'. Affiche les noms des 3 variables les plus corrélées avec Price (en valeur absolue, hors Price elle-même).",
        "expected_output": None,
        "validation_type": "free"
    },
    {
        "id": 15,
        "name": "Détection d'outliers (prix)",
        "category": "Analyse",
        "prompt": "Charge USA_Housing.csv. Utilise la méthode IQR pour détecter les outliers dans la colonne 'Price' (valeurs < Q1-1.5*IQR ou > Q3+1.5*IQR). Affiche le nombre d'outliers détectés.",
        "expected_output": None,
        "validation_type": "free"
    }
]