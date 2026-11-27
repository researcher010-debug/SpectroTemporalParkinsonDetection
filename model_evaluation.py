
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    classification_report
)
from model_training import (
    SOURCE_DIR,
    MODEL_DIR,
    DEVICE,
    SEED,
    load_recordings,
    extract_fused_features
)
from architecture import SpectralCNNEncoder, TemporalCNNEncoder

RESULTS_DIR = Path("results")
METRICS_DIR = RESULTS_DIR / "metrics"
PLOTS_DIR = RESULTS_DIR / "plots"
CONFUSION_DIR = RESULTS_DIR / "confusion_matrices"
CURVES_DIR = RESULTS_DIR / "curves"
FEATURE_DIM = 128
DROPOUT = 0.3

def create_directories():
    for directory in [METRICS_DIR, PLOTS_DIR, CONFUSION_DIR, CURVES_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

def load_saved_models():
    spectral_encoder = SpectralCNNEncoder(
        input_channels=1,
        feature_dim=FEATURE_DIM,
        dropout=DROPOUT
    ).to(DEVICE)
    temporal_encoder = TemporalCNNEncoder(
        input_channels=1,
        feature_dim=FEATURE_DIM,
        dropout=DROPOUT
    ).to(DEVICE)
    spectral_encoder.load_state_dict(
        torch.load(MODEL_DIR / "spectral_encoder.pth", map_location=DEVICE, weights_only=True)
    )
    temporal_encoder.load_state_dict(
        torch.load(MODEL_DIR / "temporal_encoder.pth", map_location=DEVICE, weights_only=True)
    )
    spectral_encoder.eval()
    temporal_encoder.eval()
    with open(MODEL_DIR / "best_model.pkl", "rb") as file:
        classifier = pickle.load(file)
    with open(MODEL_DIR / "feature_scaler.pkl", "rb") as file:
        scaler = pickle.load(file)
    with open(MODEL_DIR / "class_names.json", "r") as file:
        class_names = json.load(file)
    return spectral_encoder, temporal_encoder, classifier, scaler, class_names

def calculate_metrics(classifier, features, labels):
    predictions = classifier.predict(features)
    probabilities = classifier.predict_proba(features)[:, 1]
    tn, fp, fn, tp = confusion_matrix(
        labels, predictions, labels=[0, 1]
    ).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1_score": float(f1_score(labels, predictions, zero_division=0)),
        "specificity": float(specificity),
        "mcc": float(matthews_corrcoef(labels, predictions)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(average_precision_score(labels, probabilities)),
        "true_positive": int(tp),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn)
    }

def save_metrics(train_metrics, test_metrics, class_names):
    metrics = {
        "training": train_metrics,
        "testing": test_metrics,
        "class_names": class_names
    }
    with open(METRICS_DIR / "evaluation_metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)
    dataframe = pd.DataFrame([
        {"Dataset": "Training", **train_metrics},
        {"Dataset": "Testing", **test_metrics}
    ])
    dataframe.to_csv(METRICS_DIR / "evaluation_metrics.csv", index=False)
    return metrics

def plot_confusion_matrix(classifier, features, labels, class_names, dataset_name):
    predictions = classifier.predict(features)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    ax.set_title(f"{dataset_name} Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    threshold = matrix.max() / 2 if matrix.max() > 0 else 0
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(matrix[i, j]),
                ha="center",
                va="center",
                color="white" if matrix[i, j] > threshold else "black",
                fontsize=12
            )
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(CONFUSION_DIR / f"{dataset_name.lower()}_confusion_matrix.png", dpi=300)
    plt.close(fig)

def plot_roc_curve(classifier, features, labels, dataset_name):
    probabilities = classifier.predict_proba(features)[:, 1]
    fpr, tpr, _ = roc_curve(labels, probabilities)
    auc = roc_auc_score(labels, probabilities)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, label=f"ROC-AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{dataset_name} ROC Curve")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"{dataset_name.lower()}_roc_curve.png", dpi=300)
    plt.close(fig)

def plot_precision_recall_curve(classifier, features, labels, dataset_name):
    probabilities = classifier.predict_proba(features)[:, 1]
    precision, recall, _ = precision_recall_curve(labels, probabilities)
    ap = average_precision_score(labels, probabilities)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(recall, precision, label=f"Average Precision = {ap:.4f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"{dataset_name} Precision-Recall Curve")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"{dataset_name.lower()}_pr_curve.png", dpi=300)
    plt.close(fig)

def plot_training_history():
    history_path = MODEL_DIR / "history.json"
    if not history_path.exists():
        print("Training history not found")
        return
    with open(history_path, "r") as file:
        history = json.load(file)
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(epochs, history["train_loss"], label="Training Loss")
    ax.plot(epochs, history["validation_loss"], label="Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("CNN Training and Validation Loss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CURVES_DIR / "training_validation_loss.png", dpi=300)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(epochs, history["train_accuracy"], label="Training Accuracy")
    ax.plot(epochs, history["validation_accuracy"], label="Validation Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("CNN Training and Validation Accuracy")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CURVES_DIR / "training_validation_accuracy.png", dpi=300)
    plt.close(fig)

def save_classification_reports(classifier, train_features, train_labels, test_features, test_labels, class_names):
    for name, features, labels in [
        ("training", train_features, train_labels),
        ("testing", test_features, test_labels)
    ]:
        predictions = classifier.predict(features)
        report = classification_report(
            labels,
            predictions,
            labels=[0, 1],
            target_names=class_names,
            zero_division=0,
            output_dict=True
        )
        with open(METRICS_DIR / f"{name}_classification_report.json", "w") as file:
            json.dump(report, file, indent=4)

def evaluate_model():
    create_directories()
    recordings, labels, _ = load_recordings()
    train_recordings, test_recordings, train_labels, test_labels = train_test_split(
        recordings,
        labels,
        test_size=0.30,
        random_state=SEED,
        stratify=labels
    )
    spectral_encoder, temporal_encoder, classifier, scaler, class_names = load_saved_models()
    train_features = extract_fused_features(
        train_recordings, spectral_encoder, temporal_encoder
    )
    test_features = extract_fused_features(
        test_recordings, spectral_encoder, temporal_encoder
    )
    train_features = scaler.transform(train_features)
    test_features = scaler.transform(test_features)
    train_metrics = calculate_metrics(classifier, train_features, train_labels)
    test_metrics = calculate_metrics(classifier, test_features, test_labels)
    save_metrics(train_metrics, test_metrics, class_names)
    save_classification_reports(
        classifier,
        train_features,
        train_labels,
        test_features,
        test_labels,
        class_names
    )
    for name, features, target in [
        ("Training", train_features, train_labels),
        ("Testing", test_features, test_labels)
    ]:
        plot_confusion_matrix(classifier, features, target, class_names, name)
        plot_roc_curve(classifier, features, target, name)
        plot_precision_recall_curve(classifier, features, target, name)
    plot_training_history()
    print("\nTRAINING PERFORMANCE")
    for metric, value in train_metrics.items():
        print(f"{metric}: {value:.4f}")
    print("\nTESTING PERFORMANCE")
    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}")
    print("\nEvaluation completed successfully")

if __name__ == "__main__":
    evaluate_model()
