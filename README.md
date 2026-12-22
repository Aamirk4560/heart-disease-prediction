# ❤️ Heart Disease Prediction

A Streamlit app that estimates the risk of heart disease from 11 clinical measurements.

> This is a learning project, not a medical device. Always consult a doctor about your health.

## Features

- Simple form with explained medical terms
- Shows a probability instead of only yes or no
- Works without a cholesterol value

## How it works

A random forest is trained on 918 patient records when the app starts. Missing blood pressure and cholesterol values are filled with the median.

Results from 5-fold cross-validation (run `python model.py` to repeat it):

| Accuracy | Precision | Recall | ROC AUC |
|---|---|---|---|
| 86.4% | 85.9% | 90.6% | 0.924 |

## Getting started

You need Python 3.11 or newer.

```bash
git clone https://github.com/Aamirk4560/heart-disease-prediction.git
cd heart-disease-prediction
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `model.py` | Data preparation, training and evaluation |
| `data/heart_data.csv` | Patient records used for training |
| `data/featured_data.csv` | Earlier version with hand-made categories, kept for reference |
| `test_app.py` | Tests |

## Tests

```bash
pip install pytest
python -m pytest
```

## Limitations

- 172 of the 918 records have no cholesterol value.
- The records may not represent every population.

## Author

Aamir Ali ([@Aamirk4560](https://github.com/Aamirk4560))
