
"""Download and prepare the UCI Cleveland Heart Disease dataset."""

from pathlib import Path
import pandas as pd

DATA_DIR = Path("dataset")
DATA_DIR.mkdir(exist_ok=True)

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak",
    "slope", "ca", "thal", "num"
]


def main():

    output = DATA_DIR / "heart_disease.csv"
    LOCAL_FILE = DATA_DIR / "processed.cleveland.data"

    print("Loading the UCI Cleveland Heart Disease dataset...")

    if not LOCAL_FILE.exists():
        raise FileNotFoundError(
            "Place processed.cleveland.data inside the dataset folder."
        )

    df = pd.read_csv(
        LOCAL_FILE,
        header=None,
        names=COLUMNS,
        na_values="?"
    )

    df["num"] = pd.to_numeric(df["num"], errors="coerce")
    df = df.dropna(subset=["num"]).copy()

    # Convert original target 0-4 into binary target 0-1
    df["target"] = (df["num"] > 0).astype(int)

    df = df.drop(columns=["num"])

    df.to_csv(output, index=False)

    print(f"Saved {len(df)} records and {len(df.columns)} columns.")
    print(f"Dataset saved to: {output}")

    print("\nTarget mapping:")
    print("0 = Original target 0")
    print("1 = Original target 1, 2, 3, or 4")

    print("\nMissing values:")
    print(df.isnull().sum())


if __name__ == "__main__":
    main()
