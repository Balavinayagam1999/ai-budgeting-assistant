import gradio as gr
import pandas as pd
import joblib
import numpy as np

from load_data import load_dataset
from feature_engineering import create_features
from overspending import (
    compute_category_ratios,
    train_spending_models,
    detect_overspending
)
from recommendation import generate_recommendations
from xgboost_model import train_xgboost


# =========================
# LOAD & PREPARE DATA
# =========================
df = load_dataset()

# Derive stress labels as integers directly (no string mapping needed)
df = create_features(df)

# Validate — log what the label distribution looks like so you can catch issues early
label_counts = df['financial_stress_level'].value_counts().sort_index()
print("Label distribution:\n", label_counts)

nan_count = df['financial_stress_level'].isna().sum()
if nan_count > 0:
    print(f"WARNING: {nan_count} rows have NaN stress labels and will be dropped.")
    df = df.dropna(subset=['financial_stress_level'])

df['financial_stress_level'] = df['financial_stress_level'].astype(int)

df['savings_rate'] = (df['monthly_income'] - df['monthly_expense_total']) / df['monthly_income']

df = compute_category_ratios(df)
spending_models, spending_feature_cols = train_spending_models(df)


# =========================
# TRAIN CLASSIFICATION MODEL
# =========================
reverse_mapping = {
    0: 'Low Stress',
    1: 'Medium Stress',
    2: 'High Stress'
}

feature_cols = [
    'monthly_income',
    'monthly_expense_total',
    'debt_to_income_ratio',
    'discretionary_spending',
    'essential_spending'
]

X = df[feature_cols]
y = df['financial_stress_level']

# Compute class weights so rare High Stress examples aren't drowned out
class_counts = np.bincount(y)
total = len(y)
sample_weights = np.array([total / (len(class_counts) * class_counts[label]) for label in y])

model = train_xgboost(X, y, sample_weight=sample_weights)

print("Trained on class distribution:", dict(zip(*np.unique(y, return_counts=True))))


# =========================
# LOAD REGRESSION MODEL
# =========================
reg_model = joblib.load("finance_model.joblib")


# =========================
# AUTO-COMPUTE TOTAL EXPENSES
# =========================
def compute_total(discretionary, essential):
    return (discretionary or 0) + (essential or 0)


# =========================
# MAIN FUNCTION
# =========================
def analyze_user(income, debt_ratio, discretionary, essential):
    expense = (discretionary or 0) + (essential or 0)

    # Rule-based stress override: if ratio clearly exceeds a threshold, trust the math
    expense_to_income = expense / income if income else 0
    if expense_to_income < 0.75:
        rule_prediction = 'Low Stress'
    elif expense_to_income < 1.0:
        rule_prediction = 'Medium Stress'
    else:
        rule_prediction = 'High Stress'

    user_row = {
        'monthly_income': income,
        'monthly_expense_total': expense,
        'debt_to_income_ratio': debt_ratio,
        'discretionary_spending': discretionary,
        'essential_spending': essential,
        'savings_rate': max(0, (income - expense) / income) if income else 0,
        'total_monthly_expenses': expense
    }

    user_df = pd.DataFrame([{
        'monthly_income': income,
        'monthly_expense_total': expense,
        'debt_to_income_ratio': debt_ratio,
        'discretionary_spending': discretionary,
        'essential_spending': essential
    }])

    # 1. Risk Prediction — use model, but fall back to rule if extreme
    pred_num = model.predict(user_df)[0]
    model_prediction = reverse_mapping[int(pred_num)]

    # If ratio is extreme (>= 1.0) and model disagrees, trust the rule
    prediction = rule_prediction if expense_to_income >= 1.0 else model_prediction

    # 2. Overspending
    flags, predicted_values = detect_overspending(
        user_row,
        spending_models,
        spending_feature_cols
    )

    # 3. Recommendations
    recs = generate_recommendations(user_row, predicted_values)

    # 4. Savings Prediction
    reg_input = pd.DataFrame([{
        "monthly_income": income,
        "monthly_expense_total": expense
    }])

    monthly_savings = reg_model.predict(reg_input)[0]
    annual_savings = monthly_savings * 12

    # ---------------------
    # Build HTML output
    # ---------------------
    risk_colors = {
        'Low Stress':    ('#e6f4ea', '#2d6a4f', '✔ Low Stress'),
        'Medium Stress': ('#fff8e1', '#9a6c00', '⚠ Medium Stress'),
        'High Stress':   ('#fdecea', '#b71c1c', '✘ High Stress'),
    }
    risk_bg, risk_fg, risk_label = risk_colors.get(prediction, ('#f5f5f5', '#333', prediction))

    overspend_rows = ""
    for k, v in flags.items():
        if v:
            icon = "✘"
            color = "#b71c1c"
            bg = "#fdecea"
            status = "Over budget"
        else:
            icon = "✔"
            color = "#2d6a4f"
            bg = "#e6f4ea"
            status = "OK"
        overspend_rows += f"""
        <tr>
            <td style="padding:8px 12px; color:#444;">{k}</td>
            <td style="padding:8px 12px;">
                <span style="background:{bg}; color:{color}; padding:3px 10px;
                             border-radius:12px; font-size:13px; font-weight:500;">
                    {icon} {status}
                </span>
            </td>
        </tr>"""

    rec_rows = ""
    if not recs:
        rec_rows = """
        <tr><td colspan="2" style="padding:10px 12px; color:#2d6a4f; font-weight:500;">
            ✔ You're on track — no reductions needed!
        </td></tr>"""
    else:
        for k, v in recs.items():
            rec_rows += f"""
            <tr>
                <td style="padding:8px 12px; color:#444;">Reduce {k}</td>
                <td style="padding:8px 12px; font-weight:500; color:#9a6c00;">
                    ${float(v):.2f}
                </td>
            </tr>"""

    savings_color = "#2d6a4f" if annual_savings >= 0 else "#b71c1c"
    savings_status = "✔ Saving" if annual_savings >= 0 else "✘ In Deficit"

    html = f"""
    <div style="font-family: sans-serif; padding: 4px 0; display: flex; flex-direction: column; gap: 18px;">

        <!-- Risk Level -->
        <div style="background:#fff; border:1px solid #e0e0e0; border-radius:12px; overflow:hidden;">
            <div style="padding:10px 16px; background:#f7f7f7; border-bottom:1px solid #e0e0e0;
                        font-size:13px; font-weight:600; color:#555; letter-spacing:.04em; text-transform:uppercase;">
                Risk Level
            </div>
            <div style="padding:14px 16px;">
                <span style="background:{risk_bg}; color:{risk_fg}; padding:6px 16px;
                             border-radius:20px; font-size:15px; font-weight:600;">
                    {risk_label}
                </span>
            </div>
        </div>

        <!-- Overspending -->
        <div style="background:#fff; border:1px solid #e0e0e0; border-radius:12px; overflow:hidden;">
            <div style="padding:10px 16px; background:#f7f7f7; border-bottom:1px solid #e0e0e0;
                        font-size:13px; font-weight:600; color:#555; letter-spacing:.04em; text-transform:uppercase;">
                Overspending Analysis
            </div>
            <table style="width:100%; border-collapse:collapse;">
                <tbody>{overspend_rows}</tbody>
            </table>
        </div>

        <!-- Recommendations -->
        <div style="background:#fff; border:1px solid #e0e0e0; border-radius:12px; overflow:hidden;">
            <div style="padding:10px 16px; background:#f7f7f7; border-bottom:1px solid #e0e0e0;
                        font-size:13px; font-weight:600; color:#555; letter-spacing:.04em; text-transform:uppercase;">
                Recommendations
            </div>
            <table style="width:100%; border-collapse:collapse;">
                <tbody>{rec_rows}</tbody>
            </table>
        </div>

        <!-- Savings -->
        <div style="background:#fff; border:1px solid #e0e0e0; border-radius:12px; overflow:hidden;">
            <div style="padding:10px 16px; background:#f7f7f7; border-bottom:1px solid #e0e0e0;
                        font-size:13px; font-weight:600; color:#555; letter-spacing:.04em; text-transform:uppercase;">
                Savings Projection
            </div>
            <div style="padding:14px 16px; display:flex; gap:24px; flex-wrap:wrap; align-items:center;">
                <div>
                    <div style="font-size:12px; color:#888; margin-bottom:4px;">Monthly</div>
                    <div style="font-size:22px; font-weight:600; color:{savings_color};">
                        ${monthly_savings:.2f}
                    </div>
                </div>
                <div>
                    <div style="font-size:12px; color:#888; margin-bottom:4px;">12-Month Projection</div>
                    <div style="font-size:22px; font-weight:600; color:{savings_color};">
                        ${annual_savings:.2f}
                    </div>
                </div>
                <div style="margin-left:auto;">
                    <span style="background:{'#e6f4ea' if annual_savings >= 0 else '#fdecea'};
                                 color:{savings_color}; padding:6px 16px;
                                 border-radius:20px; font-size:14px; font-weight:600;">
                        {savings_status}
                    </span>
                </div>
            </div>
        </div>

    </div>
    """

    return html


# =========================
# UI
# =========================
custom_css = """
body { 
    background-color: #f8f6ff; 
}
#title { 
  text-align: center; 
  font-size: 38px; 
  font-weight: bold; 
  color: #6a5acd; 
}
.gr-box { 
    background-color: #ffffff !important; 
    border-radius: 15px; 
}
button { 
    background-color: #c8b6ff !important; 
    color: black !important; 
    border-radius: 10px !important; 
}
label, .gr-label { 
    color: black !important; 
}
"""

with gr.Blocks(css=custom_css) as demo:

    gr.Markdown("<div id='title'>💜 AI Budget Advisor</div>")

    with gr.Row():
        with gr.Column():
            income = gr.Number(label="Monthly Income ($)", value=4000)
            debt = gr.Number(label="Debt-to-Income Ratio", value=0.3)

        with gr.Column():
            discretionary = gr.Number(label="Discretionary Spending ($)", value=1200)
            essential = gr.Number(label="Essential Spending ($)", value=1800)
            total_display = gr.Number(label="Total Monthly Expenses ($)", value=3000, interactive=False)

    discretionary.change(fn=compute_total, inputs=[discretionary, essential], outputs=total_display)
    essential.change(fn=compute_total, inputs=[discretionary, essential], outputs=total_display)

    analyze_btn = gr.Button("Analyze Budget")
    output = gr.HTML()

    analyze_btn.click(fn=analyze_user, inputs=[income, debt, discretionary, essential], outputs=output)


# =========================
# RUN
# =========================
if __name__ == "__main__":
    demo.launch()