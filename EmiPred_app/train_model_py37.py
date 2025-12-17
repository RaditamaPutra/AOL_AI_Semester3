import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
import joblib


def main():
    base_dir = Path(__file__).parent
    data_path = base_dir / "DatasetAI.csv"
    model_path = base_dir / "RDM_py37.pkl"

    print(f"Loading dataset from: {data_path}")
    df = pd.read_csv(data_path)

    feature_cols = ["CarTotal", "MotorTotal", "TrafficCongestion", "AvgSpeed"]
    target_col = "EmmisionTotal"

    X = df[feature_cols]
    y = df[target_col]

    print("Training RandomForestRegressor model for EmmisionTotal...")
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X, y)

    print(f"Saving model to: {model_path}")
    # joblib on Python 3.7 will use a pickle protocol compatible with Python 3.7
    joblib.dump(model, model_path)

    print("Done. You can now point your Streamlit app to 'RDM_py37.pkl'.")


if __name__ == "__main__":
    main()


