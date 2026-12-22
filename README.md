# AI-Based Student Performance Analyzer

A beginner-friendly learning project that:
- predicts estimated student marks using Scikit-learn Linear Regression;
- loads and processes data with Pandas;
- provides a simple interface using Streamlit;
- optionally uses an LLM API to explain the prediction in plain language.

## Important
The included CSV is synthetic sample data created for practice. Predictions are
illustrative only and should not be used for real academic decisions. Model quality
depends on the data; this sample is not a validated educational model.

## Setup (Windows)

1. Install Python 3.10 or newer.
2. Open Command Prompt or VS Code terminal inside this project folder.
3. Create and activate a virtual environment:

   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

4. Install packages:

   ```bash
   pip install -r requirements.txt
   ```

5. Train the ML model:

   ```bash
   python train_model.py
   ```

6. Start the app:

   ```bash
   streamlit run app.py
   ```

## Optional: enable AI-generated explanations

1. Copy `.env.example` and rename the copy to `.env`.
2. Add your own API key after `OPENAI_API_KEY=`.
3. Restart the Streamlit app.

Keep `.env` private. Never upload API keys to GitHub or share them in screenshots.
The app still works without an API key; it will show a basic explanation instead.

## Project flow

Student inputs -> trained Linear Regression model -> estimated marks -> optional LLM explanation.

## Resume note

Add this project to your resume only after you have run it, understood the code,
and tested it yourself. Be transparent that the sample dataset is synthetic.
