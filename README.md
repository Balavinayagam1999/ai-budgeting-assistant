# AI Budgeting Assistant

A small web app that takes your monthly income, debt-to-income ratio and spending, and tells you:

- your **financial stress level** (low, medium or high)
- whether your discretionary or essential spending is **higher than expected** for your profile
- **how much to cut** in each category
- your **projected savings** for the month and over 12 months

We built this as our group project for CMPT 310. It is written in Python, with XGBoost and scikit-learn models behind a Gradio interface.

## How it works

| Part | Model | File |
| --- | --- | --- |
| Stress level | XGBoost classifier | `src/xgboost_model.py`, `src/app.py` |
| Expected spending per category | Random Forest regressors | `src/overspending.py` |
| Suggested cuts | Actual minus expected spending | `src/recommendation.py` |
| Savings projection | XGBoost regressor | `src/XGRegression.py` |

**Stress level.** The training labels come from the ratio of monthly expenses to income: below 0.75 is low, 0.75 up to 1.0 is medium, and 1.0 or above is high. The app weights the classes so the rarer high-stress rows aren't drowned out. If your expenses are at or above your income, the app always reports high stress, whatever the model says.

**Overspending.** Each Random Forest learns typical spending from income, savings rate and total expenses. A category is flagged when actual spending is more than 1.2 times the expected amount. A cut is suggested whenever spending is above the expected amount, even if it isn't flagged.

**Savings.** The regressor predicts monthly savings from income and total expenses, and the app multiplies that by 12.

We first planned to use a neural network, but XGBoost worked better on this kind of tabular data. The network is still in `src/neural_net.py`, and the app doesn't use it.

## Run it

```bash
git clone https://github.com/Balavinayagam1999/ai-budgeting-assistant.git
cd ai-budgeting-assistant
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd src
python app.py
```

Then open the local address that Gradio prints.

Run every script from inside `src/`, because the data and model paths are relative to it. scikit-learn 1.8.0 needs Python 3.11 or newer.

| Script | What it does |
| --- | --- |
| `python app.py` | Trains the stress and spending models, loads the saved savings model and starts the web app |
| `python XGRegression.py` | Retrains the savings model and saves it as `finance_model.joblib` |
| `python main.py` | Trains the stress classifier with SMOTE on an 80/20 split, prints its accuracy, and shows the overspending check for one row. It also retrains and overwrites `finance_model.joblib` |
| `python test.py` | Predicts savings for one sample person with the saved model |

If `finance_model.joblib` won't load, run `python XGRegression.py` to rebuild it.

## Data

`data/personal_finance_tracker_dataset.csv` has 3,000 rows and 25 columns. It is a synthetic personal finance dataset from Kaggle, so it doesn't describe real people.

## Results and limits

The project report gives about 98.5% test accuracy for the stress classifier. The labels are calculated from income and expenses, which the model also sees as inputs, so this shows that it learned the rule and not that it predicts real financial stress.

- The data is synthetic and may not match real spending.
- Savings in the dataset never go below zero, so the savings model can't learn to project a deficit.
- The 1.2 overspending threshold was chosen by trial and may not suit everyone.

This is a course project, not financial advice.

## More detail

- [Final report](docs/final-report.pdf)
- [How-to guide](docs/how-to-guide.pdf)
