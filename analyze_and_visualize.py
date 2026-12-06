"""Inspect the dataset and create the five required project graphs."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA = Path("dataset/heart_disease.csv")
OUT = Path("graphs")
OUT.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")

def main():
    if not DATA.exists():
        raise FileNotFoundError("Dataset not found. Run: python create_dataset.py")
    df = pd.read_csv(DATA)
    print("\nFIRST FIVE RECORDS\n", df.head())
    print("\nROWS AND COLUMNS:", df.shape)
    print("\nDATA TYPES\n", df.dtypes)
    print("\nSUMMARY\n", df.describe(include="all"))
    print("\nMISSING VALUES\n", df.isna().sum())

    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="target")
    plt.title("Records in Each Target Class")
    plt.xlabel("Target class (0 = label negative, 1 = label positive)")
    plt.ylabel("Number of records")
    plt.tight_layout()
    plt.savefig(OUT / "target_count.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 5))
    sns.histplot(data=df, x="age", bins=20, kde=True)
    plt.title("Age Distribution")
    plt.xlabel("Age (years)")
    plt.ylabel("Number of records")
    plt.tight_layout()
    plt.savefig(OUT / "age_distribution.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 5))
    sns.histplot(data=df, x="chol", bins=20, kde=True)
    plt.title("Cholesterol Distribution")
    plt.xlabel("Serum cholesterol (dataset units; commonly mg/dl)")
    plt.ylabel("Number of records")
    plt.tight_layout()
    plt.savefig(OUT / "cholesterol_distribution.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 5))
    sns.boxplot(data=df, x="target", y="thalach")
    plt.title("Maximum Heart Rate Across Target Classes")
    plt.xlabel("Target class")
    plt.ylabel("Maximum heart rate recorded")
    plt.tight_layout()
    plt.savefig(OUT / "heart_rate_comparison.png", dpi=160)
    plt.close()

    plt.figure(figsize=(11, 8))
    sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(OUT / "correlation_heatmap.png", dpi=160)
    plt.close()

    print(f"\nFive required graphs saved in: {OUT.resolve()}")
    print("Interpretation reminder: describe patterns in this dataset; correlation does not prove causation.")

if __name__ == "__main__":
    main()
