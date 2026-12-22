# AI-Based Student Performance Analyzer

A beginner-friendly machine learning project that:

- Predicts estimated student marks using Scikit-learn Linear Regression.
- Loads and processes data using Pandas.
- Provides a simple user interface using Streamlit.
- Optionally uses an LLM API to explain predictions in plain language.

## Important

The included CSV is synthetic sample data created for practice. Predictions are illustrative only and should not be used for real academic decisions.

## Setup (Windows)

1. Install Python 3.10 or newer.
2. Open the terminal inside the project folder.
3. Create and activate a virtual environment:

   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Train the ML model:

   ```bash
   python train_model.py
   ```

6. Start the application:

   ```bash
   streamlit run app.py
   ```

## Optional: AI-generated explanations

1. Copy `.env.example` and rename the copy to `.env`.
2. Add your API key after `OPENAI_API_KEY=`.
3. Restart the Streamlit application.

Keep `.env` private. Never upload API keys to GitHub.

The application also works without an API key.

## Project Flow

Student Inputs → Trained Linear Regression Model → Estimated Marks → Optional AI Explanation

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit
- OpenAI API (Optional)

## Resume Note

Use this project in your resume after running, understanding, and testing the code. Mention that the sample dataset is synthetic.