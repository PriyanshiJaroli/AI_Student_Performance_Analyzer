from pathlib import Path
import os
import joblib
import streamlit as st
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "student_marks_model.joblib"
load_dotenv(BASE_DIR / ".env")

st.set_page_config(page_title="Student Performance Analyzer", page_icon="📚")
st.title("📚 AI-Based Student Performance Analyzer")
st.write(
    "Enter study details to estimate marks. This is an educational demo, "
    "not an official assessment tool."
)

if not MODEL_PATH.exists():
    st.warning("The model has not been trained yet. Run `python train_model.py` first.")
    st.stop()

model = joblib.load(MODEL_PATH)

st.subheader("Student details")
study_hours = st.slider("Study hours per day", 0.0, 12.0, 5.0, 0.5)
attendance = st.slider("Attendance (%)", 0.0, 100.0, 85.0, 1.0)
previous_marks = st.slider("Previous marks (%)", 0.0, 100.0, 70.0, 1.0)

if st.button("Predict performance", type="primary"):
    predicted = float(model.predict([[study_hours, attendance, previous_marks]])[0])
    predicted = max(0.0, min(100.0, predicted))
    st.metric("Estimated marks", f"{predicted:.1f} / 100")

    st.subheader("Explanation")
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            prompt = (
                "Explain this student marks estimate in 2-3 simple sentences. "
                "Do not claim certainty or judge the student. Mention that it is only "
                "a model estimate.\n"
                f"Study hours/day: {study_hours}; attendance: {attendance}%; "
                f"previous marks: {previous_marks}%; estimated marks: {predicted:.1f}/100."
            )
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You explain educational data clearly and responsibly."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.4,
            )
            st.write(response.choices[0].message.content)
        except Exception as exc:
            st.info("The AI explanation service could not be reached. Showing a basic explanation instead.")
            st.caption(f"Technical detail: {exc}")
            st.write(
                f"The model estimates {predicted:.1f} marks from the details entered. "
                "This is an estimate based on the sample training data, not a guaranteed result."
            )
    else:
        st.write(
            f"The model estimates {predicted:.1f} marks from the details entered. "
            "This is an estimate based on the sample training data, not a guaranteed result."
        )
        st.caption("To enable AI-generated explanations, add your own API key to the .env file.")

with st.expander("About this project"):
    st.write(
        "The prediction uses a Scikit-learn Linear Regression model trained on "
        "an illustrative CSV dataset. Pandas loads the data, and Streamlit provides "
        "the user interface. If an API key is configured, an LLM generates a short explanation."
    )
