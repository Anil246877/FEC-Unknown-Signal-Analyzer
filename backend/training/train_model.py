
from pathlib import Path
import sys
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.features import FEATURE_NAMES


def main():
    dataset = ROOT / "dataset" / "fec_dataset.csv"
    model_dir = ROOT / "app" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    if not dataset.exists():
        raise FileNotFoundError(
            "Dataset not found. Run: python training/generate_dataset.py"
        )

    df = pd.read_csv(dataset)

    X = df[FEATURE_NAMES]
    y = df["scheme"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    print("\nClassification report:\n")
    print(classification_report(y_test, pred, digits=4))

    print("Confusion matrix:")
    print(confusion_matrix(y_test, pred, labels=model.classes_))

    model_path = model_dir / "fec_model.pkl"
    joblib.dump(model, model_path)

    print(f"\nModel saved to: {model_path}")


if __name__ == "__main__":
    main()
