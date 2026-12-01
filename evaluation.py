import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    log_loss,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
)

from sklearn.preprocessing import label_binarize

def evaluate_multiclass_classifier(
    model,
    val_loader,
    device,
    num_classes=4,
    class_names=None,
    print_misclassified=True,
    max_print=50,
    plot_cm=True,
    plot_confidence_hist=True,
    plot_roc=True,
    plot_pr=True,
    roc_auc_multi_class="ovr",
    eps=1e-12,
):

    if class_names is None:
        class_names = [f"Class {i}" for i in range(num_classes)]

    model.eval()

    y_true = []
    y_pred = []
    y_prob = []

    printed = 0

    with torch.no_grad():

        for batch in val_loader:

            inputs, mask, labels, name = batch

            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)

            probs = torch.softmax(outputs, dim=1)

            if labels.dim() > 1 and labels.shape[-1] == num_classes:
                true_cls = torch.argmax(labels, dim=1)
            else:
                true_cls = labels.long().view(-1)

            pred_cls = torch.argmax(probs, dim=1)

            y_true.extend(true_cls.cpu().numpy())
            y_pred.extend(pred_cls.cpu().numpy())
            y_prob.extend(probs.cpu().numpy())

            # Print misclassified samples
            if print_misclassified and printed < max_print:

                conf, _ = torch.max(probs, dim=1)

                for i in range(len(true_cls)):

                    if pred_cls[i].item() != true_cls[i].item():

                        if printed >= max_print:
                            break

                        printed += 1

                        sample_name = (
                            name[i]
                            if isinstance(name, (list, tuple))
                            else str(name)
                        )

                        print(
                            f"[MIS] {sample_name} | "
                            f"true={class_names[true_cls[i].item()]} | "
                            f"pred={class_names[pred_cls[i].item()]} | "
                            f"conf={conf[i].item():.3f}"
                        )

   
    # Convert to numpy
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    y_prob = np.clip(y_prob, eps, 1 - eps)
    y_prob = y_prob / y_prob.sum(axis=1, keepdims=True)

    y_true_bin = label_binarize(
        y_true,
        classes=np.arange(num_classes)
    )

    # Overall Metrics
    
    metrics = {}

    metrics["Macro F1"] = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    metrics["Balanced Accuracy"] = balanced_accuracy_score(
        y_true,
        y_pred,
    )

    metrics["MCC"] = matthews_corrcoef(
        y_true,
        y_pred,
    )

    metrics["Accuracy"] = accuracy_score(
        y_true,
        y_pred,
    )

    metrics["Weighted F1"] = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    metrics["Log Loss"] = log_loss(
        y_true,
        y_prob,
    )

    metrics["Macro ROC-AUC"] = roc_auc_score(
        y_true,
        y_prob,
        multi_class=roc_auc_multi_class,
        average="macro",
    )

    metrics["Macro PR-AUC"] = average_precision_score(
        y_true_bin,
        y_prob,
        average="macro",
    )

    top2 = np.argsort(y_prob, axis=1)[:, -2:]

    metrics["Top-2 Accuracy"] = np.mean([
        y_true[i] in top2[i]
        for i in range(len(y_true))
    ])

    metrics_df = pd.DataFrame.from_dict(
        metrics,
        orient="index",
        columns=["Value"]
    )

    print("\n==============================")
    print("OVERALL METRICS")
    print("==============================")
    print(metrics_df.round(4))

    # Class Distribution
    support = np.bincount(
        y_true,
        minlength=num_classes
    )

    support_df = pd.DataFrame(
        {"Count": support},
        index=class_names
    )

    print("\n==============================")
    print("CLASS DISTRIBUTION")
    print("==============================")
    print(support_df)

    # Per-Class Metrics
    per_class_df = pd.DataFrame(
        {
            "Precision": precision_score(
                y_true,
                y_pred,
                average=None,
                labels=np.arange(num_classes),
                zero_division=0,
            ),
            "Recall": recall_score(
                y_true,
                y_pred,
                average=None,
                labels=np.arange(num_classes),
                zero_division=0,
            ),
            "F1": f1_score(
                y_true,
                y_pred,
                average=None,
                labels=np.arange(num_classes),
                zero_division=0,
            ),
            "Support": support,
        },
        index=class_names,
    )

    roc_auc_dict = {}
    pr_auc_dict = {}

    for i in range(num_classes):

        try:
            roc_auc_dict[class_names[i]] = roc_auc_score(
                y_true_bin[:, i],
                y_prob[:, i]
            )
        except Exception:
            roc_auc_dict[class_names[i]] = np.nan

        try:
            pr_auc_dict[class_names[i]] = average_precision_score(
                y_true_bin[:, i],
                y_prob[:, i]
            )
        except Exception:
            pr_auc_dict[class_names[i]] = np.nan

    per_class_df["ROC-AUC"] = [
        roc_auc_dict[c] for c in class_names
    ]

    per_class_df["PR-AUC"] = [
        pr_auc_dict[c] for c in class_names
    ]

    print("\n==============================")
    print("PER-CLASS METRICS")
    print("==============================")
    print(per_class_df.round(4))

    # Classification Report
    
    print("\n==============================")
    print("CLASSIFICATION REPORT")
    print("==============================")

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=class_names,
            digits=4,
            zero_division=0,
        )
    )

    # Confusion Matrices
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(num_classes)
    )

    cm_norm = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(num_classes),
        normalize="true"
    )

    if plot_cm:

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(12, 5)
        )

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=axes[0]
        )

        axes[0].set_title("Confusion Matrix")
        axes[0].set_xlabel("Predicted")
        axes[0].set_ylabel("True")

        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=axes[1]
        )

        axes[1].set_title("Normalized Confusion Matrix")
        axes[1].set_xlabel("Predicted")
        axes[1].set_ylabel("True")

        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')

    # Confidence Histogram
    
    if plot_confidence_hist:

        confidence = np.max(y_prob, axis=1)

        correct = y_true == y_pred

        plt.figure(figsize=(6, 4))

        plt.hist(
            confidence[correct],
            bins=20,
            alpha=0.7,
            label="Correct"
        )

        plt.hist(
            confidence[~correct],
            bins=20,
            alpha=0.7,
            label="Incorrect"
        )

        plt.xlabel("Max Softmax Probability")
        plt.ylabel("Count")
        plt.title("Prediction Confidence")
        plt.legend()
        plt.tight_layout()
        plt.savefig('confidence_histogram.png', dpi=300, bbox_inches='tight')

    # ROC Curves
    
    if plot_roc:

        plt.figure(figsize=(6, 6))

        for i in range(num_classes):

            fpr, tpr, _ = roc_curve(
                y_true_bin[:, i],
                y_prob[:, i]
            )

            plt.plot(
                fpr,
                tpr,
                label=f"{class_names[i]} (AUC={roc_auc_dict[class_names[i]]:.3f})"
            )

        plt.plot([0, 1], [0, 1], "k--")

        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("One-vs-Rest ROC Curves")
        plt.legend()
        plt.tight_layout()
        plt.savefig('roc.png', dpi=300, bbox_inches='tight')

    # Precision-Recall Curves
    
    if plot_pr:

        plt.figure(figsize=(6, 6))

        for i in range(num_classes):

            precision, recall, _ = precision_recall_curve(
                y_true_bin[:, i],
                y_prob[:, i]
            )

            plt.plot(
                recall,
                precision,
                label=f"{class_names[i]} (AP={pr_auc_dict[class_names[i]]:.3f})"
            )

        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("One-vs-Rest Precision-Recall Curves")
        plt.legend()
        plt.tight_layout()
        plt.savefig('precision_recall.png', dpi=300, bbox_inches='tight')

    return (
        metrics_df,
        per_class_df,
        support_df,
        cm,
        cm_norm
    )
