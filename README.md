# Legendary Pokémon Predictor

A small API that predicts whether a Pokémon is **legendary or mythical** from its base stats, height and weight.

Built with Python, pandas, scikit-learn and FastAPI.

## How it works

- **Data:** CSV files from [PokeAPI](https://github.com/PokeAPI/pokeapi), default forms only.
- **Features:** HP, attack, defense, special attack, special defense, speed, height, weight.
- **Model:** random forest (100 trees), with a decision threshold of 0.3.

## Running it

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train.py                 # downloads the data and saves the model
python -m uvicorn app:app --reload
```

Then open http://127.0.0.1:8000/docs.

## Example

`POST /predict` (height in decimetres, weight in hectograms)

```json
{"hp": 35, "attack": 55, "defense": 40, "special_attack": 50, "special_defense": 50, "speed": 90, "height": 4, "weight": 60}
```

Response:

```json
{"legendary": false, "probability": 0.005}
```

## Results

Test set of 205 Pokémon, 19 of them legendary or mythical:

| Precision | Recall | F1 | Accuracy |
|---|---|---|---|
| 0.53 | 0.47 | 0.50 | 0.91 |

The model found 9 of the 19. Accuracy alone is misleading here: always answering "no" would score about 0.91.

## Limitations

- Only about 9% of Pokémon are legendary or mythical, so there are few examples to learn from.
- The test set is small, so one Pokémon changes recall by about 5 points.