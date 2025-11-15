import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

import gradio as gr

DATASET_PATH = "bank-full.csv"
MODEL_PATH = "model.joblib"

# -------------------------------------------------------------------
# Load dataset
# -------------------------------------------------------------------
def load_dataset(path=DATASET_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at: {path}. Please put 'bank-full.csv' in the same directory as app.py."
        )

    df = pd.read_csv(path, sep=";")
    return df


# -------------------------------------------------------------------
# Train or load model
# -------------------------------------------------------------------
def train_or_load_model():
    if os.path.exists(MODEL_PATH):
        print("Loading existing model...")
        return joblib.load(MODEL_PATH)

    print("Training model...")
    df = load_dataset()

    # Only numeric features from your notebook
    FEATURES = ["age", "balance", "duration", "campaign", "pdays", "previous"]
    TARGET = "y"

    df = df[FEATURES + [TARGET]].dropna()

    X = df[FEATURES]
    y = df[TARGET].map({"yes": 1, "no": 0})  # convert target to numeric

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(
            n_estimators=200,
            random_state=42
        ))
    ])

    pipeline.fit(X_train, y_train)
    joblib.dump(pipeline, MODEL_PATH)

    return pipeline


model = train_or_load_model()

# -------------------------------------------------------------------
# Prediction
# -------------------------------------------------------------------
def predict_subscription(age, balance, duration, campaign, pdays, previous):
    input_df = pd.DataFrame([{
        "age": age,
        "balance": balance,
        "duration": duration,
        "campaign": campaign,
        "pdays": pdays,
        "previous": previous
    }])

    proba = model.predict_proba(input_df)[0][1]
    pred = "Subscribe" if proba >= 0.5 else "Not Subscribe"

    explanation = (
        f"Based on the provided client information, the model estimates "
        f"a **{proba*100:.2f}% probability** that the client will subscribe to "
        f"the term-deposit offer."
    )

    return pred, round(proba, 3), explanation


# -------------------------------------------------------------------
# Feature importance plot
# -------------------------------------------------------------------
def plot_feature_importance():
    rf = model.named_steps["rf"]
    features = ["age", "balance", "duration", "campaign", "pdays", "previous"]

    importances = rf.feature_importances_
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(features, importances)
    ax.set_xlabel("Importance")
    ax.set_title("Feature Importance (Random Forest)")
    plt.tight_layout()
    return fig


# -------------------------------------------------------------------
# Gradio UI
# -------------------------------------------------------------------
with gr.Blocks(title="Term Deposit Subscription Predictor") as demo:

    gr.Markdown("# 💼 Bank Term-Deposit Subscription Predictor")

    with gr.Tab("Prediction"):
        gr.Markdown("Enter client information:")

        age = gr.Number(label="Age", value=30)
        balance = gr.Number(label="Account Balance", value=0)
        duration = gr.Number(label="Last Contact Duration (sec)", value=100)
        campaign = gr.Number(label="Number of Contacts During Campaign", value=1)
        pdays = gr.Number(label="Days Since Last Contact (pdays)", value=999)
        previous = gr.Number(label="Previous Contacts Before Campaign", value=0)

        btn = gr.Button("Predict Subscription")

        pred_output = gr.Textbox(label="Prediction")
        proba_output = gr.Number(label="Subscription Probability (0–1)")
        explanation_output = gr.Markdown()

        btn.click(
            predict_subscription,
            inputs=[age, balance, duration, campaign, pdays, previous],
            outputs=[pred_output, proba_output, explanation_output]
        )

    with gr.Tab("Feature Importance"):
    	gr.Markdown("### 🔍 Model Feature Importance")

    	plot_btn = gr.Button("Show Feature Importance")
    	plot_output = gr.Plot()  # no need for 'plot' argument

    # Button click should call a function that returns a figure
    	plot_btn.click(fn=plot_feature_importance, outputs=plot_output)

# -------------------------------------------------------------------
# Launch Gradio App
# -------------------------------------------------------------------
if __name__ == "__main__":
    demo.launch()

