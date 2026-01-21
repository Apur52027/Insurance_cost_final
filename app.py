import gradio as gr
import pandas as pd
import pickle
import numpy as np

# Load model
with open("rf_model.pkl", "rb") as f:
    best_model = pickle.load(f)


def get_bmi_category(bmi):
    if bmi < 18.5:
        return "under"
    elif bmi < 25:
        return "normal"
    elif bmi < 30:
        return "over"
    elif bmi < 35:
        return "obese"
    else:
        return "extreme"


def predict(age, sex, bmi, children, smoker, region):
    bmi_category = get_bmi_category(bmi)

    data = pd.DataFrame([{
        "age": int(age),
        "children": int(children),
        "sex": sex,
        "smoker": smoker,
        "region": region,
        "bmi_category": bmi_category
    }])

    pred = best_model.predict(data)[0]
    return f"Predicted Insurance Cost: ${pred:.2f}"


interface = gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(label="Age"),
        gr.Dropdown(["male", "female"], label="Sex"),
        gr.Number(label="BMI"),
        gr.Number(label="Children"),
        gr.Dropdown(["yes", "no"], label="Smoker"),
        gr.Dropdown(
            ["southwest", "southeast", "northwest", "northeast"],
            label="Region"
        ),
    ],
    outputs="text",
    title="Insurance Cost Prediction App",
    description="Random Forest model with BMI categorization"
)


interface.launch(share=True)
