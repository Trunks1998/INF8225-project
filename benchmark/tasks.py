# benchmark/tasks.py

TASKS = [
    # ----- Partie 1 : Prétraitement (sans modification du fichier) -----
    {
        "id": 1,
        "name": "Comptage des colonnes numériques",
        "category": "Prétraitement",
        "prompt": "Avec les données USA_Housing.csv, identifie les colonnes numériques du jeu de données et affiche uniquement leur nombre.",
        "expected_output": 6,
        "validation_type": "numeric"
    },
    {
        "id": 2,
        "name": "Identification de la colonne non numérique",
        "category": "Prétraitement",
        "prompt": "Avec les données USA_Housing.csv, identifie la ou les colonnes non numériques qui nécessiteraient un encodage avant une modélisation. Affiche uniquement leur nom, séparé par des virgules s'il y en a plusieurs.",
        "expected_output": "Address",
        "validation_type": "keyword"
    },
    {
        "id": 3,
        "name": "Filtrage (maisons avec >5 pièces)",
        "category": "Prétraitement",
        "prompt": "Avec les données USA_Housing.csv, filtre les lignes où 'Avg. Area Number of Rooms' est supérieur à 5. Affiche uniquement le nombre de lignes restantes.",
        "expected_output": 4873,
        "validation_type": "numeric"
    },

    # ----- Partie 2 : Manipulation de données -----
    {
        "id": 4,
        "name": "Création colonne Price_per_Room",
        "category": "Manipulation",
        "prompt": "Avec les données USA_Housing.csv, crée une nouvelle colonne 'Price_per_Room' = Price / 'Avg. Area Number of Rooms'. Calcule ensuite la moyenne de cette nouvelle colonne et affiche uniquement la valeur avec 2 décimales.",
        "expected_output": 177646.07,
        "validation_type": "numeric"
    },
    {
        "id": 5,
        "name": "Agrégation par revenu moyen",
        "category": "Manipulation",
        "prompt": "Avec les données USA_Housing.csv, regroupe 'Avg. Area Income' par tranches arrondies aux 10000 près, calcule le prix moyen par tranche, puis affiche uniquement la tranche ayant le prix moyen le plus élevé.",
        "expected_output": 110000,
        "validation_type": "numeric"
    },
    {
        "id": 6,
        "name": "Tri par prix décroissant",
        "category": "Manipulation",
        "prompt": "Avec les données USA_Housing.csv, trie les maisons par prix décroissant et affiche uniquement les 3 prix les plus élevés, séparés par des virgules, avec 2 décimales.",
        "expected_output": [2469065.59, 2370231.32, 2332110.74],
        "validation_type": "numeric_list"
    },

    # ----- Partie 3 : Ingénierie des caractéristiques -----
    {
        "id": 7,
        "name": "Création de House_Age",
        "category": "Ingénierie",
        "prompt": "Avec les données USA_Housing.csv, considère que l'année actuelle est 2025. Crée une colonne 'House_Age' = 2025 - 'Avg. Area House Age'. Calcule ensuite l'âge moyen et affiche uniquement la valeur avec 1 décimale.",
        "expected_output": 2019.0,
        "validation_type": "numeric"
    },
    {
        "id": 8,
        "name": "Catégorisation du prix (tertiles)",
        "category": "Ingénierie",
        "prompt": "Avec les données USA_Housing.csv, crée une colonne 'Price_Category' avec les valeurs 'Bas', 'Moyen', 'Haut' selon les tertiles de la colonne 'Price' (3 groupes égaux). Affiche uniquement le nombre de maisons dans chaque catégorie au format Bas: x, Moyen: y, Haut: z.",
        "expected_output": {"Bas": 1667, "Moyen": 1666, "Haut": 1667},
        "validation_type": "category_counts"
    },
    {
        "id": 9,
        "name": "Prix moyen par nombre de chambres",
        "category": "Ingénierie",
        "prompt": "Avec les données USA_Housing.csv, regroupe 'Avg. Area Number of Bedrooms' après arrondi à l'entier le plus proche, calcule le prix moyen pour chaque groupe, puis affiche uniquement le nombre de chambres associé au prix moyen le plus élevé.",
        "expected_output": 6,
        "validation_type": "numeric"
    },

    # ----- Partie 4 : Statistiques et corrélation -----
    {
        "id": 10,
        "name": "Statistiques descriptives du prix",
        "category": "Statistiques",
        "prompt": "Avec les données USA_Housing.csv, calcule la moyenne, la médiane et l'écart-type de la colonne 'Price'. Affiche uniquement ces trois valeurs avec 2 décimales, séparées par des virgules.",
        "expected_output": [1232072.65, 1232669.38, 353117.63],
        "validation_type": "stats_triplet"
    },
    {
        "id": 11,
        "name": "Corrélation Price vs Income",
        "category": "Corrélation",
        "prompt": "Avec les données USA_Housing.csv, calcule la corrélation de Pearson entre 'Price' et 'Avg. Area Income'. Affiche uniquement le coefficient avec 3 décimales.",
        "expected_output": 0.640,
        "validation_type": "numeric"
    },

    # ----- Partie 5 : Apprentissage automatique -----
    {
        "id": 12,
        "name": "Régression linéaire simple",
        "category": "ML",
        "prompt": "Avec les données USA_Housing.csv, entraîne une régression linéaire pour prédire 'Price' à partir de 'Avg. Area Income' uniquement. Calcule ensuite le score R² sur ce même jeu de données et affiche uniquement la valeur avec 3 décimales.",
        "expected_output": 0.409,
        "validation_type": "numeric"
    },
    {
        "id": 13,
        "name": "Régression linéaire multiple",
        "category": "ML",
        "prompt": "Avec les données USA_Housing.csv, entraîne une régression linéaire pour prédire 'Price' avec toutes les colonnes numériques sauf 'Price'. Ignore la colonne 'Address'. Calcule ensuite le score R² sur ce même jeu de données et affiche uniquement la valeur avec 3 décimales.",
        "expected_output": 0.918,
        "validation_type": "numeric"
    },

    # ----- Partie 6 : Analyse avancée -----
    {
        "id": 14,
        "name": "Top 3 variables corrélées",
        "category": "Analyse",
        "prompt": "Avec les données USA_Housing.csv, calcule la corrélation de chaque variable numérique avec 'Price'. Exclue 'Price' elle-même, trie les corrélations par valeur absolue décroissante, puis affiche uniquement les noms des 3 variables les plus corrélées, séparés par des virgules.",
        "expected_output": ["Avg. Area Income", "Avg. Area House Age", "Area Population"],
        "validation_type": "keyword_list"
    },
    {
        "id": 15,
        "name": "Détection d'outliers (prix)",
        "category": "Analyse",
        "prompt": "Avec les données USA_Housing.csv, utilise la méthode IQR sur la colonne 'Price' pour détecter les outliers (valeurs < Q1 - 1.5*IQR ou > Q3 + 1.5*IQR). Affiche uniquement le nombre d'outliers détectés.",
        "expected_output": 35,
        "validation_type": "numeric"
    }
]
