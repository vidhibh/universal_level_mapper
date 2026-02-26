import streamlit as st

from models.predictor import predict
from monitoring.prediction_logger import append_prediction

st.set_page_config(page_title="Universal Job Level Predictor", layout="wide")

st.title("Universal Job Title -> Level Predictor (L0-L9)")
st.write("Alias-aware, universal, and explainable level prediction for any job title.")

title = st.text_input(
    "Enter any Job Title",
    placeholder="e.g. Principal Machine Learning Engineer, Staff SWE, Head of AI",
)

if st.button("Predict Level"):
    if not title.strip():
        st.warning("Please enter a job title.")
    else:
        result = predict(title)
        append_prediction(result)

        if result["confidence"] > 0.5:
            st.success(f"Predicted Level: {result['predicted_level']}")
            st.info(f"Predicted Family: {result['predicted_family']}")
            st.metric("Confidence Score", f"{result['confidence']:.2f}")

            if result["is_low_conf"] or result["is_new_title"]:
                st.warning(
                    f"Review flag: {result['review_reason']} "
                    f"(raw similarity: {result['raw_similarity']:.2f})"
                )

            st.subheader("Alias Interpretation")
            st.write(result["alias_match"])

            st.subheader("Detected Seniority Signals")
            st.write(result["seniority_signals"] if result["seniority_signals"] else "None")

            st.subheader("Enterprise Rubric (Family-Level)")
            st.json(result["family_rubric"])

            st.subheader("Hard Adjacent-Level Boundaries")
            st.write(result["boundary_text"])

            st.subheader("Detailed Analysis")
            st.text(result["explanation"])
        else:
            st.error("Low confidence prediction (< 0.5). Title may be ambiguous.")
