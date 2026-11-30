import argparse
from pathlib import Path

import joblib
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from modules.dataset import TARGET, read_listings


MODEL_PATH = Path(__file__).resolve().parent / "models" / "best_model.joblib"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test_path", type=Path, required=True, help="Path to the raw test CSV")
    args = parser.parse_args()
    test_path = args.test_path
    test = read_listings(test_path)
    if TARGET not in test:
        parser.error(f"The test file must contain the {TARGET} column.")
    if len(test) < 2 or test[TARGET].isna().any():
        parser.error(f"The test file must contain at least two rows with known {TARGET} values.")

    model = joblib.load(MODEL_PATH)
    prediction = model.predict(test.drop(columns=TARGET))
    actual = test[TARGET]
    metrics = (
        f"R2={r2_score(actual, prediction):.6f}"
        f"|MAE={mean_absolute_error(actual, prediction):.6f}"
        f"|RMSE={root_mean_squared_error(actual, prediction):.6f}"
    )

    predictions_path = test_path.with_name(f"{test_path.stem}_predicts.csv")
    metrics_path = test_path.with_name(f"{test_path.stem}_metrics.txt")
    read_listings(test_path, as_text=True).assign(predict=prediction).to_csv(
        predictions_path, sep="\t", encoding="utf-8-sig", lineterminator="\n", index=False,
    )
    metrics_path.write_text(metrics + "\n", encoding="utf-8")
    print(metrics)


if __name__ == "__main__":
    main()
