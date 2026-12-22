from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "student_performance.csv"
MODEL_PATH = BASE_DIR / "models" / "student_marks_model.joblib"

def main():
    data = pd.read_csv(DATA_PATH)
    features = ["study_hours", "attendance", "previous_marks"]
    X = data[features]
    y = data["final_marks"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print(f"Model saved to: {MODEL_PATH}")
    print(f"Mean Absolute Error: {mae:.2f} marks")
    print(f"R2 score: {r2:.3f}")
    print("Note: this is a learning project using illustrative sample data.")

if __name__ == "__main__":
    main()
