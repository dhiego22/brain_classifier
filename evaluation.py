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
import warnings

def evaluate_classifier(
    model,
    val_loader,
    device,
    num_classes,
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

    if num_classes < 2:
        raise ValueError("num_classes must be >= 2")

    if roc_auc_multi_class not in ("ovr", "ovo"):
        raise ValueError(
            "roc_auc_multi_class must be 'ovr' or 'ovo'"
        )

    if class_names is None:
        class_names = [
            f"Class {i}" for i in range(num_classes)
        ]

    if len(class_names) != num_classes:
        raise ValueError(
            f"Expected {num_classes} class names, "
            f"but received {len(class_names)}"
        )

    class_names = list(class_names)
    classes = np.arange(num_classes)

    model.eval()

    y_true = []
    y_pred = []
    y_prob = []

    printed = 0

    # Model inference
    with torch.no_grad():

        for batch in val_loader:

            inputs, mask, labels, name = batch

            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)

            # Expected output:
            # (batch_size, num_classes)
            if (
                outputs.ndim != 2
                or outputs.shape[1] != num_classes
            ):
                raise ValueError(
                    "Model output must have shape "
                    f"(batch_size, {num_classes}). "
                    f"Received {tuple(outputs.shape)}"
                )

            probs = torch.softmax(outputs, dim=1)

            # Handle one-hot or integer labels
            if (
                labels.dim() > 1
                and labels.shape[-1] == num_classes
            ):
                true_cls = torch.argmax(labels, dim=1)

            else:
                true_cls = labels.long().view(-1)

            pred_cls = torch.argmax(probs, dim=1)

            y_true.extend(
                true_cls.cpu().numpy()
            )

            y_pred.extend(
                pred_cls.cpu().numpy()
            )

            y_prob.extend(
                probs.cpu().numpy()
            )

            # Print misclassified samples
            if print_misclassified and printed < max_print:

                conf, _ = torch.max(probs, dim=1)

                for i in range(len(true_cls)):

                    if (
                        pred_cls[i].item()
                        != true_cls[i].item()
                    ):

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


    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    if len(y_true) == 0:
        raise ValueError("Validation dataset is empty")

    if np.any((y_true < 0) | (y_true >= num_classes)):
        raise ValueError(
            "True labels must be integers between "
            f"0 and {num_classes - 1}"
        )

    if not np.all(np.isfinite(y_prob)):
        raise ValueError(
            "Model probabilities contain NaN or infinity"
        )

    # Numerical stability
    y_prob = np.clip(y_prob, eps, 1 - eps)

    y_prob = (
        y_prob
        / y_prob.sum(axis=1, keepdims=True)
    )

    # Consistent one-hot encoding for ANY number of classes
    # Shape: (N, num_classes)
    y_true_bin = np.eye(num_classes, dtype=int)[y_true]


    support = np.bincount(
        y_true,
        minlength=num_classes
    )

    support_df = pd.DataFrame(
        {"Count": support},
        index=class_names
    )

    present_classes = np.flatnonzero(support > 0)

    if len(present_classes) < num_classes:
        missing = [
            class_names[i]
            for i in classes
            if support[i] == 0
        ]

        warnings.warn(
            f"Some classes are absent from validation: "
            f"{missing}. Some metrics may be undefined."
        )


    metrics = {}

    metrics["Accuracy"] = accuracy_score(
        y_true,
        y_pred
    )

    metrics["Balanced Accuracy"] = balanced_accuracy_score(
        y_true,
        y_pred
    )

    metrics["MCC"] = matthews_corrcoef(
        y_true,
        y_pred
    )

    metrics["Macro F1"] = f1_score(
        y_true,
        y_pred,
        labels=classes,
        average="macro",
        zero_division=0
    )

    metrics["Weighted F1"] = f1_score(
        y_true,
        y_pred,
        labels=classes,
        average="weighted",
        zero_division=0
    )

    metrics["Log Loss"] = log_loss(
        y_true,
        y_prob,
        labels=classes
    )


    roc_auc_dict = {}
    pr_auc_dict = {}

    for i in range(num_classes):

        binary_true = y_true_bin[:, i]
        class_prob = y_prob[:, i]

        # ROC-AUC requires positive AND negative samples
        if len(np.unique(binary_true)) == 2:

            roc_auc_dict[class_names[i]] = roc_auc_score(
                binary_true,
                class_prob
            )

        else:

            roc_auc_dict[class_names[i]] = np.nan

        # Average precision requires positive samples
        if np.sum(binary_true) > 0:

            pr_auc_dict[class_names[i]] = (
                average_precision_score(
                    binary_true,
                    class_prob
                )
            )

        else:

            pr_auc_dict[class_names[i]] = np.nan


    if num_classes == 2:

        # Binary classification:
        # use probability of positive class (class 1)

        if len(present_classes) == 2:

            metrics["Macro ROC-AUC"] = roc_auc_score(
                y_true,
                y_prob[:, 1]
            )

        else:

            metrics["Macro ROC-AUC"] = np.nan

    else:

        # Multiclass classification

        if len(present_classes) == num_classes:

            metrics["Macro ROC-AUC"] = roc_auc_score(
                y_true,
                y_prob,
                labels=classes,
                multi_class=roc_auc_multi_class,
                average="macro"
            )

        else:

            # Full multiclass ROC-AUC is not computed
            # when one or more classes are missing.
            metrics["Macro ROC-AUC"] = np.nan


    valid_pr = [
        value
        for value in pr_auc_dict.values()
        if np.isfinite(value)
    ]

    if len(valid_pr) == num_classes:

        metrics["Macro PR-AUC"] = np.mean(valid_pr)

    else:

        metrics["Macro PR-AUC"] = np.nan


    if num_classes > 2:

        top2 = np.argsort(
            y_prob,
            axis=1
        )[:, -2:]

        metrics["Top-2 Accuracy"] = np.mean([
            y_true[i] in top2[i]
            for i in range(len(y_true))
        ])

    else:

        metrics["Top-2 Accuracy"] = np.nan


    metrics_df = pd.DataFrame.from_dict(
        metrics,
        orient="index",
        columns=["Value"]
    )

    print("\n==============================")
    print("OVERALL METRICS")
    print("==============================")

    print(metrics_df.round(4))

    print("\n==============================")
    print("CLASS DISTRIBUTION")
    print("==============================")

    print(support_df)

    per_class_df = pd.DataFrame(
        {
            "Precision": precision_score(
                y_true,
                y_pred,
                average=None,
                labels=classes,
                zero_division=0
            ),

            "Recall": recall_score(
                y_true,
                y_pred,
                average=None,
                labels=classes,
                zero_division=0
            ),

            "F1": f1_score(
                y_true,
                y_pred,
                average=None,
                labels=classes,
                zero_division=0
            ),

            "Support": support,
        },
        index=class_names
    )

    per_class_df["ROC-AUC"] = [
        roc_auc_dict[c]
        for c in class_names
    ]

    per_class_df["PR-AUC"] = [
        pr_auc_dict[c]
        for c in class_names
    ]

    print("\n==============================")
    print("PER-CLASS METRICS")
    print("==============================")

    print(per_class_df.round(4))


    print("\n==============================")
    print("CLASSIFICATION REPORT")
    print("==============================")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=classes,
            target_names=class_names,
            digits=4,
            zero_division=0
        )
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=classes
    )

    cm_norm = confusion_matrix(
        y_true,
        y_pred,
        labels=classes,
        normalize="true"
    )

    if plot_cm:

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(
                max(12, num_classes * 2.5),
                max(5, num_classes * 1.2)
            )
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

        axes[1].set_title(
            "Normalized Confusion Matrix"
        )

        axes[1].set_xlabel("Predicted")
        axes[1].set_ylabel("True")

        plt.tight_layout()

        plt.savefig(
            "confusion_matrix.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)


    if plot_confidence_hist:

        confidence = np.max(
            y_prob,
            axis=1
        )

        correct = y_true == y_pred

        fig = plt.figure(figsize=(6, 4))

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

        plt.savefig(
            "confidence_histogram.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)


    if plot_roc:

        fig = plt.figure(figsize=(6, 6))

        plotted = False

        for i in range(num_classes):

            binary_true = y_true_bin[:, i]

            # Skip classes without positive and negative samples
            if len(np.unique(binary_true)) < 2:
                continue

            fpr, tpr, _ = roc_curve(
                binary_true,
                y_prob[:, i]
            )

            auc = roc_auc_dict[class_names[i]]

            plt.plot(
                fpr,
                tpr,
                label=(
                    f"{class_names[i]} "
                    f"(AUC={auc:.3f})"
                )
            )

            plotted = True

        plt.plot(
            [0, 1],
            [0, 1],
            "k--",
            label="Chance"
        )

        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")

        plt.title("ROC Curves")

        if plotted:
            plt.legend()

        plt.tight_layout()

        plt.savefig(
            "roc.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)


    if plot_pr:

        fig = plt.figure(figsize=(6, 6))

        plotted = False

        for i in range(num_classes):

            binary_true = y_true_bin[:, i]

            # Skip classes without positive samples
            if np.sum(binary_true) == 0:
                continue

            precision, recall, _ = (
                precision_recall_curve(
                    binary_true,
                    y_prob[:, i]
                )
            )

            ap = pr_auc_dict[class_names[i]]

            plt.plot(
                recall,
                precision,
                label=(
                    f"{class_names[i]} "
                    f"(AP={ap:.3f})"
                )
            )

            plotted = True

        plt.xlabel("Recall")
        plt.ylabel("Precision")

        plt.title(
            "Precision-Recall Curves"
        )

        if plotted:
            plt.legend()

        plt.tight_layout()

        plt.savefig(
            "precision_recall.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

    return (
        metrics_df,
        per_class_df,
        support_df,
        cm,
        cm_norm
    )
