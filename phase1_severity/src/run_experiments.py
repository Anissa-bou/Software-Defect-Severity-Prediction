
"""Exécute les expériences de prédiction de la gravité des défauts.

Le script teste les quatre configurations de métriques avec les mêmes
10 divisions des données. La préparation des données est réalisée dans
chaque groupe d'entraînement pour éviter les fuites d'information.

Les résultats enregistrés comprennent les scores, les prédictions,
les rapports statistiques, les matrices de confusion et les graphiques.

Utilisation depuis le dossier principal du projet :
    python src/run_experiments.py
    python src/run_experiments.py --data-dir prepared_data --n-bootstrap 1000
"""
from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


SEED = 42
N_SPLITS = 10
LABELS = ["HEALTHY", "SLIGHTLY_DEFECTED", "SERIOUSLY_DEFECTED"]
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}

CONFIGURATIONS = {
    "01_traditional_20_metrics.csv": "Basic — 20 traditional metrics",
    "02_new_10_metrics.csv": "New — 10 proposed metrics",
    "03_selected_26_metrics.csv": "Selected — 20 traditional + 6 proposed",
    "04_all_30_metrics.csv": "Full — all 30 metrics",
}

ID_COLUMNS = {"project_version", "class_name", "bug_count", "severity_label"}


def holm_adjust(p_values: list[float]) -> list[float]:
    """Applique la correction de Holm aux valeurs p."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=float)
    running_max = 0.0

    for rank, idx in enumerate(order):
        candidate = (m - rank) * p[idx]
        running_max = max(running_max, candidate)
        adjusted[idx] = min(running_max, 1.0)

    return adjusted.tolist()


def bootstrap_mean_ci(
    values: np.ndarray,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Calcule l'intervalle de confiance à 95 % par bootstrap."""
    values = np.asarray(values, dtype=float)

    if values.size == 0:
        return float("nan"), float("nan")

    indices = rng.integers(0, values.size, size=(n_bootstrap, values.size))
    bootstrap_means = values[indices].mean(axis=1)
    low, high = np.percentile(bootstrap_means, [2.5, 97.5])

    return float(low), float(high)


def build_pipeline(seed: int = SEED) -> Pipeline:
    """Prépare le modèle et les étapes de traitement des données."""
    logistic_regression = LogisticRegression(
        solver="lbfgs",
        max_iter=5000,
        random_state=seed,
    )

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", OneVsRestClassifier(logistic_regression)),
        ]
    )


def calculate_fold_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> dict:
    """Calcule les mesures de performance pour un fold."""
    return {
        "auc_ovr": roc_auc_score(
            y_true,
            y_proba,
            labels=np.arange(len(LABELS)),
            multi_class="ovr",
            average="macro",
        ),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def row_keys(df: pd.DataFrame) -> pd.Series:
    """Crée une clé pour identifier chaque classe."""
    if not {"project_version", "class_name"}.issubset(df.columns):
        raise ValueError(
            "Le fichier CSV doit contenir les colonnes "
            "project_version et class_name."
        )

    normalized_names = df["class_name"].astype(str).map(
        lambda value: re.sub(r"\s+", "", value)
    )

    return df["project_version"].astype(str) + "\x1f" + normalized_names


def load_configuration_from_frame(
    df: pd.DataFrame,
    source_name: str,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Vérifie les données et sépare les métriques des étiquettes."""

    if "severity_label" not in df.columns:
        raise ValueError(f"{source_name} : colonne severity_label absente.")

    if df["severity_label"].isna().any():
        raise ValueError(f"{source_name} : certaines étiquettes sont manquantes.")

    unknown = sorted(set(df["severity_label"].astype(str)) - set(LABELS))
    if unknown:
        raise ValueError(f"{source_name} : étiquettes inconnues : {unknown}")

    feature_columns = [
        column for column in df.columns if column not in ID_COLUMNS
    ]

    if "bug_count" in feature_columns or "severity_label" in feature_columns:
        raise AssertionError(
            "bug_count et severity_label ne doivent pas être utilisés "
            "comme entrées du modèle."
        )

    if not feature_columns:
        raise ValueError(f"{source_name} : aucune métrique trouvée.")

    X = df[feature_columns].apply(pd.to_numeric, errors="coerce")
    y = df["severity_label"].map(LABEL_TO_ID).astype(int)

    if set(y.unique()) != set(range(len(LABELS))):
        raise ValueError(
            f"{source_name} : les trois classes de gravité sont nécessaires."
        )

    return X, y, feature_columns


def run_configuration(
    filename: str,
    display_name: str,
    splits: list[tuple[np.ndarray, np.ndarray]],
    n_bootstrap: int,
    seed: int,
    data_dir: Path,
    reference_order: list[str],
) -> tuple[dict, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:

    data_path = data_dir / filename
    df = pd.read_csv(data_path)

    keys = row_keys(df)

    if keys.duplicated().any() or set(keys) != set(reference_order):
        raise ValueError(
            f"Les classes ne correspondent pas au jeu de données Basic : {filename}"
        )

    df["_alignment_key"] = keys
    df = df.set_index("_alignment_key").loc[reference_order].reset_index(drop=True)

    X, y, feature_columns = load_configuration_from_frame(df, filename)

    fold_rows: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []

    y_true_oof = y.to_numpy(dtype=int)
    y_pred_oof = np.full(len(y), -1, dtype=int)
    proba_oof = np.full((len(y), len(LABELS)), np.nan, dtype=float)

    for fold_number, (train_idx, test_idx) in enumerate(splits, start=1):
        model = build_pipeline(seed)

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train = y.iloc[train_idx].to_numpy()
        y_test = y.iloc[test_idx].to_numpy()

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test).astype(int)
        y_proba = model.predict_proba(X_test)

        # Vérifie que chaque probabilité correspond à la bonne classe.
        class_order = model.named_steps["classifier"].classes_
        aligned = np.zeros((len(test_idx), len(LABELS)), dtype=float)

        for source_col, class_id in enumerate(class_order):
            aligned[:, int(class_id)] = y_proba[:, source_col]

        metrics = calculate_fold_metrics(y_test, y_pred, aligned)

        fold_rows.append({
            "configuration": display_name,
            "fold": fold_number,
            **metrics,
        })

        y_pred_oof[test_idx] = y_pred
        proba_oof[test_idx] = aligned

        fold_output = df.iloc[test_idx][
            [
                c for c in ["project_version", "class_name", "bug_count"]
                if c in df.columns
            ]
        ].copy()

        fold_output.insert(0, "fold", fold_number)
        fold_output.insert(0, "configuration", display_name)
        fold_output["actual_label"] = [LABELS[v] for v in y_test]
        fold_output["predicted_label"] = [LABELS[v] for v in y_pred]

        for class_id, label in enumerate(LABELS):
            fold_output[f"probability_{label.lower()}"] = aligned[:, class_id]

        prediction_frames.append(fold_output)

    fold_df = pd.DataFrame(fold_rows)
    prediction_df = pd.concat(prediction_frames, ignore_index=True)

    rng = np.random.default_rng(
        seed + list(CONFIGURATIONS).index(filename)
    )

    summary = {
        "configuration_file": filename,
        "configuration": display_name,
        "number_of_classes": len(df),
        "number_of_metrics": len(feature_columns),
        "missing_feature_values_before_imputation": int(X.isna().sum().sum()),
    }

    for metric in [
        "auc_ovr",
        "f1_macro",
        "precision_macro",
        "recall_macro",
        "accuracy",
    ]:
        values = fold_df[metric].to_numpy()

        summary[f"{metric}_mean"] = float(np.mean(values))
        summary[f"{metric}_std"] = float(np.std(values, ddof=0))

        if metric in {"auc_ovr", "f1_macro", "accuracy"}:
            low, high = bootstrap_mean_ci(values, n_bootstrap, rng)
            summary[f"{metric}_ci95_low"] = low
            summary[f"{metric}_ci95_high"] = high

    if np.any(y_pred_oof < 0) or np.isnan(proba_oof).any():
        raise RuntimeError(
            f"Les prédictions ne sont pas complètes pour : {display_name}"
        )

    return (
        summary,
        fold_df,
        y_true_oof,
        y_pred_oof,
        proba_oof,
        prediction_df,
    )


def run_mann_whitney(
    configuration: str,
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> list[dict]:
    """Compare les probabilités de chaque classe avec celles des autres classes."""

    raw = []
    p_values = []

    for class_id, label in enumerate(LABELS):
        positive_scores = probabilities[y_true == class_id, class_id]
        negative_scores = probabilities[y_true != class_id, class_id]

        test = mannwhitneyu(
            positive_scores,
            negative_scores,
            alternative="greater",
            method="asymptotic",
        )

        effect = (
            2 * test.statistic
            / (len(positive_scores) * len(negative_scores))
            - 1
        )

        raw.append({
            "configuration": configuration,
            "class_tested": label,
            "n_true_class": len(positive_scores),
            "n_other_classes": len(negative_scores),
            "u_statistic": float(test.statistic),
            "rank_biserial_effect": float(effect),
            "p_value": float(test.pvalue),
        })

        p_values.append(float(test.pvalue))

    adjusted = holm_adjust(p_values)

    for row, p_adj in zip(raw, adjusted):
        row["p_value_holm_within_configuration"] = p_adj
        row["significant_0_05_after_holm"] = p_adj < 0.05

    return raw


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Exécute les expériences de prédiction de la gravité des défauts."
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("prepared_data"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
    )

    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )

    args = parser.parse_args()

    project_root = Path.cwd()

    data_dir = (
        args.data_dir
        if args.data_dir.is_absolute()
        else project_root / args.data_dir
    )

    output_dir = (
        args.output_dir
        if args.output_dir.is_absolute()
        else project_root / args.output_dir
    )

    reports_dir = output_dir / "reports"
    figures_dir = output_dir / "figures"

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    missing_files = [
        name for name in CONFIGURATIONS
        if not (data_dir / name).is_file()
    ]

    if missing_files:
        raise FileNotFoundError(
            f"Fichiers CSV préparés introuvables dans {data_dir} : {missing_files}"
        )

    # Prépare les mêmes divisions pour les quatre configurations.
    first_df = pd.read_csv(data_dir / next(iter(CONFIGURATIONS)))

    first_y = first_df["severity_label"].map(LABEL_TO_ID).astype(int)
    reference_order = row_keys(first_df).tolist()

    if len(set(reference_order)) != len(reference_order):
        raise ValueError(
            "Le jeu de données Basic contient des classes en double."
        )

    basic_label_by_key = dict(zip(reference_order, first_y.tolist()))

    for filename in CONFIGURATIONS:
        candidate = pd.read_csv(data_dir / filename)
        candidate_keys = row_keys(candidate)

        if (
            candidate_keys.duplicated().any()
            or set(candidate_keys) != set(reference_order)
        ):
            raise ValueError(
                f"Des classes sont absentes ou en double dans {filename}."
            )

        candidate_labels = dict(
            zip(
                candidate_keys,
                candidate["severity_label"].map(LABEL_TO_ID).astype(int),
            )
        )

        if any(
            candidate_labels[key] != basic_label_by_key[key]
            for key in reference_order
        ):
            raise ValueError(
                f"Les étiquettes ne correspondent pas au jeu Basic : {filename}"
            )

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=args.seed,
    )

    shared_splits = list(
        cv.split(np.zeros(len(first_y)), first_y)
    )

    summaries = []
    all_folds = []
    all_predictions = []
    all_mw_tests = []

    oof_results: dict[
        str,
        tuple[np.ndarray, np.ndarray, np.ndarray],
    ] = {}

    for filename, display_name in CONFIGURATIONS.items():
        print(f"\nConfiguration en cours : {display_name}")

        (
            summary,
            fold_df,
            y_true_oof,
            y_pred_oof,
            proba_oof,
            prediction_df,
        ) = run_configuration(
            filename=filename,
            display_name=display_name,
            splits=shared_splits,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
            data_dir=data_dir,
            reference_order=reference_order,
        )

        summaries.append(summary)
        all_folds.append(fold_df)
        all_predictions.append(prediction_df)

        oof_results[display_name] = (
            y_true_oof,
            y_pred_oof,
            proba_oof,
        )

        all_mw_tests.extend(
            run_mann_whitney(display_name, y_true_oof, proba_oof)
        )

        print(
            f"  AUC-OVR = {summary['auc_ovr_mean']:.4f} | "
            f"F1-macro = {summary['f1_macro_mean']:.4f} | "
            f"Accuracy = {summary['accuracy_mean']:.4f}"
        )

    summary_df = pd.DataFrame(summaries)
    folds_df = pd.concat(all_folds, ignore_index=True)
    predictions_df = pd.concat(all_predictions, ignore_index=True)
    mw_df = pd.DataFrame(all_mw_tests)

    summary_df.to_csv(
        reports_dir / "performance_summary.csv",
        index=False,
    )

    # Valeurs relevées dans le mémoire précédent.
    reference_values = {
        "Basic — 20 traditional metrics": {
            "reference_auc_ovr": 0.7187,
            "reference_f1_macro": 0.4441,
            "reference_accuracy": 0.6120,
        },
        "New — 10 proposed metrics": {
            "reference_auc_ovr": 0.7189,
            "reference_f1_macro": 0.4131,
            "reference_accuracy": 0.6079,
        },
        "Selected — 20 traditional + 6 proposed": {
            "reference_auc_ovr": 0.7460,
            "reference_f1_macro": 0.4774,
            "reference_accuracy": 0.6198,
        },
        "Full — all 30 metrics": {
            "reference_auc_ovr": 0.7447,
            "reference_f1_macro": 0.4845,
            "reference_accuracy": 0.6245,
        },
    }

    comparison_rows = []

    for _, result in summary_df.iterrows():
        reference = reference_values[result["configuration"]]

        comparison_rows.append({
            "configuration": result["configuration"],

            "our_auc_ovr": result["auc_ovr_mean"],
            "reference_auc_ovr": reference["reference_auc_ovr"],
            "difference_auc_ovr": (
                result["auc_ovr_mean"] - reference["reference_auc_ovr"]
            ),

            "our_f1_macro": result["f1_macro_mean"],
            "reference_f1_macro": reference["reference_f1_macro"],
            "difference_f1_macro": (
                result["f1_macro_mean"] - reference["reference_f1_macro"]
            ),

            "our_accuracy": result["accuracy_mean"],
            "reference_accuracy": reference["reference_accuracy"],
            "difference_accuracy": (
                result["accuracy_mean"] - reference["reference_accuracy"]
            ),
        })

    memo_comparison_df = pd.DataFrame(comparison_rows)

    memo_comparison_df.to_csv(
        reports_dir / "comparison_with_memoire.csv",
        index=False,
    )

    baseline_auc = float(summary_df.iloc[0]["auc_ovr_mean"])
    baseline_f1 = float(summary_df.iloc[0]["f1_macro_mean"])

    gains = []

    for _, result in summary_df.iterrows():
        delta_auc = float(result["auc_ovr_mean"] - baseline_auc)
        delta_f1 = float(result["f1_macro_mean"] - baseline_f1)

        gains.append({
            "configuration": result["configuration"],
            "auc_ovr": float(result["auc_ovr_mean"]),
            "auc_gain_vs_basic": delta_auc,
            "auc_relative_gain_percent": (delta_auc / baseline_auc) * 100,
            "f1_macro": float(result["f1_macro_mean"]),
            "f1_gain_vs_basic": delta_f1,
            "f1_relative_gain_percent": (delta_f1 / baseline_f1) * 100,
        })

    pd.DataFrame(gains).to_csv(
        reports_dir / "gains_vs_basic.csv",
        index=False,
    )

    folds_df.to_csv(
        reports_dir / "fold_scores.csv",
        index=False,
    )

    predictions_df.to_csv(
        reports_dir / "out_of_fold_predictions.csv",
        index=False,
    )

    mw_df.to_csv(
        reports_dir / "mann_whitney_one_vs_rest.csv",
        index=False,
    )

    # Compare chaque configuration avec Basic sur les mêmes folds.
    baseline_name = CONFIGURATIONS[next(iter(CONFIGURATIONS))]
    baseline_folds = all_folds[0].set_index("fold")

    wilcoxon_rows = []

    for metric in ["auc_ovr", "f1_macro"]:
        raw_p = []
        temp_rows = []

        for filename, display_name in list(CONFIGURATIONS.items())[1:]:
            variant_folds = next(
                df for df in all_folds
                if df["configuration"].iloc[0] == display_name
            ).set_index("fold")

            differences = variant_folds[metric] - baseline_folds[metric]

            if np.allclose(differences.to_numpy(), 0.0):
                statistic, pvalue = 0.0, 1.0

            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")

                    test = wilcoxon(
                        variant_folds[metric],
                        baseline_folds[metric],
                        alternative="two-sided",
                        zero_method="wilcox",
                        method="approx",
                    )

                statistic = float(test.statistic)
                pvalue = float(test.pvalue)

            temp_rows.append({
                "metric": metric,
                "comparison": f"{display_name} vs {baseline_name}",
                "mean_fold_difference": float(differences.mean()),
                "wilcoxon_statistic": statistic,
                "p_value": pvalue,
            })

            raw_p.append(pvalue)

        adjusted = holm_adjust(raw_p)

        for row, p_adj in zip(temp_rows, adjusted):
            row["p_value_holm_within_metric"] = p_adj
            row["significant_0_05_after_holm"] = p_adj < 0.05
            wilcoxon_rows.append(row)

    pd.DataFrame(wilcoxon_rows).to_csv(
        reports_dir / "wilcoxon_vs_basic.csv",
        index=False,
    )

    # Crée les matrices de confusion et les rapports de classification.
    for display_name, (y_true, y_pred, _) in oof_results.items():
        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=np.arange(len(LABELS)),
        )

        report = classification_report(
            y_true,
            y_pred,
            labels=np.arange(len(LABELS)),
            target_names=LABELS,
            output_dict=True,
            zero_division=0,
        )

        pd.DataFrame(report).transpose().to_csv(
            reports_dir
            / f"classification_report_{display_name.lower().replace(' ', '_').replace('—', '-')}.csv"
        )

        safe_name = display_name.lower().replace(" ", "_").replace("—", "-")

        pd.DataFrame(
            cm,
            index=LABELS,
            columns=LABELS,
        ).to_csv(
            reports_dir / f"confusion_matrix_{safe_name}.csv"
        )

        fig, ax = plt.subplots(figsize=(6, 5))
        image = ax.imshow(cm)

        ax.set_title(f"Matrice de confusion — {display_name}")
        ax.set_xlabel("Classe prédite")
        ax.set_ylabel("Classe réelle")
        ax.set_xticks(
            range(len(LABELS)),
            LABELS,
            rotation=25,
            ha="right",
        )
        ax.set_yticks(range(len(LABELS)), LABELS)

        for row in range(cm.shape[0]):
            for col in range(cm.shape[1]):
                ax.text(
                    col,
                    row,
                    str(cm[row, col]),
                    ha="center",
                    va="center",
                )

        fig.colorbar(image, ax=ax)
        fig.tight_layout()

        fig.savefig(
            figures_dir / f"confusion_matrix_{safe_name}.png",
            dpi=180,
        )

        plt.close(fig)

    # Compare les scores AUC et F1 des quatre configurations.
    x = np.arange(len(summary_df))

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        x - 0.18,
        summary_df["auc_ovr_mean"],
        width=0.36,
        label="AUC-OVR",
    )

    ax.bar(
        x + 0.18,
        summary_df["f1_macro_mean"],
        width=0.36,
        label="F1 macro",
    )

    ax.set_xticks(
        x,
        [s.split(" — ")[0] for s in summary_df["configuration"]],
        rotation=15,
        ha="right",
    )

    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Performance des configurations de métriques — Phase 1")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        figures_dir / "performance_comparison.png",
        dpi=180,
    )
    plt.close(fig)

    # Compare les scores AUC avec la configuration Basic.
    fig, ax = plt.subplots(figsize=(9, 5))

    auc_values = summary_df["auc_ovr_mean"].to_numpy()
    labels = [
        name.split(" — ")[0]
        for name in summary_df["configuration"]
    ]

    bars = ax.bar(labels, auc_values)

    ax.axhline(
        baseline_auc,
        linestyle="--",
        linewidth=1.2,
        label="Référence Basic",
    )

    ax.set_ylim(
        0.65,
        min(1.0, max(auc_values) + 0.06),
    )

    ax.set_ylabel("AUC-OVR")
    ax.set_title("AUC-OVR par configuration (validation croisée en 10 folds)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    for bar, value in zip(bars, auc_values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.002,
            f"{value:.4f}",
            ha="center",
            va="bottom",
        )

    fig.tight_layout()
    fig.savefig(
        figures_dir / "auc_comparison_vs_basic.png",
        dpi=180,
    )
    plt.close(fig)

    # Enregistre les paramètres utilisés pendant l'expérience.
    run_info = {
        "seed": args.seed,
        "n_splits": N_SPLITS,
        "n_bootstrap": args.n_bootstrap,
        "labels_in_order": LABELS,
        "preprocessing": [
            "Remplacement des valeurs manquantes par la médiane",
            "Standardisation des métriques",
        ],
        "model": "OneVsRestClassifier(LogisticRegression(solver='lbfgs', max_iter=5000))",
        "cv": "Validation croisée stratifiée en 10 folds ; mêmes divisions pour toutes les configurations",
        "bootstrap": "Intervalle de confiance à 95 % calculé sur les 10 scores des folds, avec remise",
        "mann_whitney": "Pour chaque classe, comparaison des probabilités prédites entre les classes réelles et les autres classes ; test unilatéral ; correction de Holm sur les 3 classes de chaque configuration",
        "wilcoxon": "Comparaison de chaque configuration avec Basic sur les scores AUC-OVR et F1-macro des 10 folds ; test bilatéral ; correction de Holm sur les 3 comparaisons de chaque mesure",
        "important": "bug_count sert uniquement à vérifier les données et n'est jamais utilisé comme entrée du modèle. Les 9 étiquettes manquantes des fichiers proposés et complets sont récupérées depuis basic_dataset pendant la préparation.",
    }

    (
        reports_dir / "run_info.json"
    ).write_text(
        json.dumps(run_info, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nExpériences terminées.")
    print(f"Rapports enregistrés dans : {reports_dir}")
    print(f"Graphiques enregistrés dans : {figures_dir}")

    print(
        summary_df[
            [
                "configuration",
                "auc_ovr_mean",
                "f1_macro_mean",
                "accuracy_mean",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
