"""pdf_detector/ml/evaluate.py  (Abdullah - task A4)

Run from the folder that contains pdf_detector/:
  python -m pdf_detector.ml.evaluate --clean pdf_detector/data/clean.csv \
      --malicious pdf_detector/data/malware.csv
Writes figures and metrics.json to pdf_detector/docs/figures/.
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)

from pdf_detector.ml.loader import load_dataset, split
from pdf_detector.ml.train import score

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
ART = ROOT / "artifacts"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean", required=True)
    parser.add_argument("--malicious", required=True)
    args = parser.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)

    X, y, feature_names, file_names = load_dataset(args.clean, args.malicious)
    X_train, X_test, y_train, y_test = split(X, y)
    test_files = file_names.loc[X_test.index]

    bundles = {
        "RandomForest": joblib.load(ART / "model.pkl"),
        "XGBoost": joblib.load(ART / "model_xgb.pkl"),
    }
    all_metrics = {}
    plt.figure(figsize=(6, 5))

    for name, bundle in bundles.items():
        names = bundle["feature_names"]
        model = bundle["model"]
        thr = bundle["threshold"]
        Xt = X_test[names]
        proba = model.predict_proba(Xt)[:, 1]
        pred = (proba >= thr).astype(int)

        all_metrics[name] = score(model, Xt, y_test)
        print(f"\n===== {name} =====")
        print(classification_report(y_test, pred, target_names=["Benign", "Malicious"], digits=4))

        # confusion matrix
        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ConfusionMatrixDisplay(cm, display_labels=["Benign", "Malicious"]).plot(
            ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"Confusion matrix - {name}")
        short = "rf" if name == "RandomForest" else "xgb"
        fig.tight_layout()
        fig.savefig(FIG / f"confusion_matrix_{short}.png", dpi=150)
        plt.close(fig)

        # ROC (drawn on the shared figure)
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        plt.figure(1)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.4f})")

        # false negatives
        fn_mask = (y_test.values == 1) & (pred == 0)
        fn_files = test_files[fn_mask].tolist()[:10]
        print(f"False negatives ({int(fn_mask.sum())}), up to 10 shown:")
        for f in fn_files:
            print("  ", f)

    plt.figure(1)
    plt.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG / "roc_curve.png", dpi=150)
    plt.close()

    # feature importance: top 15 of the Random Forest
    rf = bundles["RandomForest"]
    imp = rf["model"].feature_importances_
    order = np.argsort(imp)[::-1][:15]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([rf["feature_names"][i] for i in order][::-1], imp[order][::-1])
    ax.set_xlabel("Importance")
    ax.set_title("Top 15 features - Random Forest")
    fig.tight_layout()
    fig.savefig(FIG / "feature_importance.png", dpi=150)
    plt.close(fig)

    with open(FIG / "metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    print("\nSaved to", FIG)
    print("EVALUATE OK")


if __name__ == "__main__":
    main()
