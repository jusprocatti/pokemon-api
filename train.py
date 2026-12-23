import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score

import joblib



def evaluate(model, X_train, y_train):
    proba = cross_val_predict(model, X_train, y_train, cv=5, method="predict_proba")[:, 1]
    for t in [0.5, 0.4, 0.3, 0.2]:
        print(t, f1_score(y_train, proba >= t))

url_pokemon = "https://raw.githubusercontent.com/PokeAPI/pokeapi/refs/heads/master/data/v2/csv/pokemon.csv"
df_pokemon = pd.read_csv(url_pokemon)

url_pokemon_stats = "https://raw.githubusercontent.com/PokeAPI/pokeapi/refs/heads/master/data/v2/csv/pokemon_stats.csv"
df_pokemon_stats = pd.read_csv(url_pokemon_stats)

url_pokemon_species = "https://raw.githubusercontent.com/PokeAPI/pokeapi/refs/heads/master/data/v2/csv/pokemon_species.csv"
df_pokemon_species = pd.read_csv(url_pokemon_species)

# print(df_pokemon_stats.head(12))
table = df_pokemon_stats.pivot(index='pokemon_id', columns='stat_id', values='base_stat')

table.columns = ["hp", "attack", "defense", "special_attack", "special_defense", "speed"]
# print(table.head())

df_pokemon = df_pokemon.merge(table, left_on='id', right_index=True)
df_pokemon = df_pokemon[df_pokemon["is_default"] == 1]

df = df_pokemon.merge(df_pokemon_species, left_on='species_id', right_on='id', suffixes=('_pokemon', '_species'))

# print(df.shape)

features = ["hp", "attack", "defense", "special_attack", "special_defense", "speed", "height", "weight"]
X = df[features]
y = ((df["is_legendary"] == 1) | (df["is_mythical"] == 1)).astype(int)
# print(X.shape, y.sum())

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
# print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)
# print(y_train.sum(), y_test.sum())

forest = RandomForestClassifier(n_estimators=200, random_state=42)
forest.fit(X_train, y_train)

# classification_report_train = classification_report(y_train, forest.predict(X_train))
# classification_report_test = classification_report(y_test, forest.predict(X_test))
# print("TRAIN")
# print(classification_report_train)
# # print("TEST")
# print(classification_report_test)

# probabilities = cross_val_predict(forest, X_train, y_train, cv=5, method='predict_proba')[:, 1]

# for threshold in [0.5, 0.4, 0.3, 0.2, 0.1]:
#     y_pred = (probabilities >= threshold).astype(int)
#     report = classification_report(y_train, y_pred)
#     print(f"Threshold: {threshold}")
#     print(report)

# proba_test = forest.predict_proba(X_test)[:, 1]
# y_pred_test = (proba_test >= 0.3).astype(int)
# print(classification_report(y_test, y_pred_test))
joblib.dump({"model": forest, "threshold": 0.3}, "pokemon_model.joblib")

