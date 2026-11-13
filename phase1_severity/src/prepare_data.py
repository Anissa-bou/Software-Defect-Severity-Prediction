
"""Prépare les quatre jeux de données pour le projet Phase 1.

Ce script prépare les données et vérifie leur contenu.
Il n'entraîne aucun modèle.

Exemple avec le fichier ZIP :
    python prepare_data.py --zip "C:\\Users\\lenovo\\Downloads\\bug_not_binarized.zip"

Exemple avec un dossier déjà extrait :
    python prepare_data.py --data-dir "C:\\path\\to\\bug_not_binarized"
"""

from __future__ import annotations

import argparse
import re
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, List

import pandas as pd


OLD_METRICS = [
    "wmc", "dit", "noc", "cbo", "rfc", "lcom", "ca", "ce", "npm", "lcom3",
    "loc", "dam", "moa", "mfa", "cam", "ic", "cbm", "amc", "max_cc", "avg_cc",
]

NEW_METRICS = [
    "Total Imports", "Total Elements", "Public Elements", "None Elements",
    "Protected Elements", "Total Exceptions", "Default Exceptions",
    "RunTime Exceptions", "CompileTime Exceptions", "ER Elements",
]

# Les six nouvelles métriques retenues dans le mémoire.
SELECTED_NEW_METRICS = [
    "Total Imports", "Public Elements", "None Elements", "Protected Elements",
    "Default Exceptions", "ER Elements",
]

EXPECTED_LABELS = ["HEALTHY", "SLIGHTLY_DEFECTED", "SERIOUSLY_DEFECTED"]


def normalize_class_name(value: object) -> str:
    """Nettoie le nom d'une classe pour faciliter la comparaison."""
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", "", str(value)).strip()


def find_dataset_root(base: Path) -> Path:
    """Cherche le dossier qui contient les trois jeux de données."""
    candidates = [base, *[p for p in base.rglob("*") if p.is_dir()]]

    for candidate in candidates:
        required = [
            candidate / "basic_dataset",
            candidate / "validation_dataset",
            candidate / "full_dataset",
        ]
        if all(p.is_dir() for p in required):
            return candidate

    raise FileNotFoundError(
        "Impossible de trouver les trois dossiers : basic_dataset, "
        "validation_dataset et full_dataset. Vérifiez le ZIP ou le chemin indiqué."
    )


def files_by_version(folder: Path, prefix: str) -> Dict[str, Path]:
    """Associe chaque version du projet à son fichier Excel."""
    result: Dict[str, Path] = {}

    for path in sorted(folder.glob("*.xlsx")):
        stem = path.stem
        expected_prefix = prefix + "_"

        if not stem.startswith(expected_prefix):
            continue

        version_key = stem[len(expected_prefix):]

        if version_key in result:
            raise ValueError(
                f"Deux fichiers existent pour la version {version_key} : {path}"
            )

        result[version_key] = path

    return result


def check_numeric_columns(df: pd.DataFrame, columns: List[str], source: str) -> None:
    """Vérifie les colonnes demandées et convertit leurs valeurs en nombres."""
    missing_columns = [c for c in columns if c not in df.columns]

    if missing_columns:
        raise ValueError(
            f"Colonnes manquantes dans {source} : {missing_columns}"
        )

    for column in columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")


def make_severity(bug_count: pd.Series) -> pd.Series:
    """Classe les classes selon leur nombre de bugs."""
    return pd.Series(
        pd.NA,
        index=bug_count.index,
        dtype="string",
    ).mask(bug_count.eq(0), "HEALTHY").mask(
        bug_count.between(1, 2, inclusive="both"), "SLIGHTLY_DEFECTED"
    ).mask(bug_count.gt(2), "SERIOUSLY_DEFECTED")


def prepare_one_version(
    version: str,
    basic_path: Path,
    validation_path: Path,
    full_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    basic = pd.read_excel(basic_path)
    validation = pd.read_excel(validation_path)
    full = pd.read_excel(full_path)

    # 1. Le fichier basic_dataset fournit le nombre de bugs et les 20 anciennes métriques.
    required_basic = ["name", "bug", *OLD_METRICS]

    if any(c not in basic.columns for c in required_basic):
        raise ValueError(f"Colonnes inattendues dans {basic_path.name}")

    basic["_join_key"] = basic["name"].map(normalize_class_name)

    if basic["_join_key"].eq("").any() or basic["_join_key"].duplicated().any():
        raise ValueError(
            f"Nom de classe manquant ou répété dans {basic_path.name}"
        )

    basic["bug_count"] = pd.to_numeric(basic["bug"], errors="coerce")

    if basic["bug_count"].isna().any():
        raise ValueError(
            f"Nombre de bugs manquant ou incorrect dans {basic_path.name}"
        )

    if (basic["bug_count"] < 0).any():
        raise ValueError(
            f"Nombre de bugs négatif dans {basic_path.name}"
        )

    basic["severity_label"] = make_severity(basic["bug_count"])

    check_numeric_columns(basic, OLD_METRICS, basic_path.name)

    label_lookup = basic[
        ["_join_key", "bug_count", "severity_label"]
    ].copy()

    # 2. On associe les lignes du validation_dataset aux classes de basic_dataset.
    if not {"Long Class Name", *NEW_METRICS}.issubset(validation.columns):
        raise ValueError(
            f"Colonnes inattendues dans {validation_path.name}"
        )

    validation["_join_key"] = validation["Long Class Name"].map(
        normalize_class_name
    )

    if validation["_join_key"].eq("").any() or validation["_join_key"].duplicated().any():
        raise ValueError(
            f"Nom de classe manquant ou répété dans {validation_path.name}"
        )

    check_numeric_columns(validation, NEW_METRICS, validation_path.name)

    validation = validation.merge(
        label_lookup,
        on="_join_key",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not validation["_merge"].eq("both").all():
        missing = int((validation["_merge"] != "both").sum())
        raise ValueError(
            f"{missing} classes du validation_dataset n'ont pas été trouvées "
            f"dans basic_dataset pour {version}"
        )

    if "buggy" in validation.columns:
        observed_buggy = pd.to_numeric(validation["buggy"], errors="coerce")
        known = observed_buggy.notna()

        if not observed_buggy[known].eq(
            validation.loc[known, "bug_count"]
        ).all():
            raise ValueError(
                f"Certains nombres de bugs ne correspondent pas dans "
                f"validation_dataset pour {version}"
            )

    validation = validation.drop(columns=["_merge", "_join_key"])

    # 3. On fait la même association pour full_dataset.
    # Les valeurs buggy manquantes sont récupérées depuis basic_dataset.
    if not {"Long Class Name", *OLD_METRICS, *NEW_METRICS}.issubset(full.columns):
        raise ValueError(
            f"Colonnes inattendues dans {full_path.name}"
        )

    full["_join_key"] = full["Long Class Name"].map(normalize_class_name)

    if full["_join_key"].eq("").any() or full["_join_key"].duplicated().any():
        raise ValueError(
            f"Nom de classe manquant ou répété dans {full_path.name}"
        )

    check_numeric_columns(full, [*OLD_METRICS, *NEW_METRICS], full_path.name)

    full = full.merge(
        label_lookup,
        on="_join_key",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not full["_merge"].eq("both").all():
        missing = int((full["_merge"] != "both").sum())
        raise ValueError(
            f"{missing} classes du full_dataset n'ont pas été trouvées "
            f"dans basic_dataset pour {version}"
        )

    if "buggy" in full.columns:
        observed_buggy = pd.to_numeric(full["buggy"], errors="coerce")
        known = observed_buggy.notna()

        if not observed_buggy[known].eq(
            full.loc[known, "bug_count"]
        ).all():
            raise ValueError(
                f"Certains nombres de bugs ne correspondent pas dans "
                f"full_dataset pour {version}"
            )

    full = full.drop(columns=["_merge", "_join_key"])

    # On prépare les colonnes de chaque jeu de données.
    # bug_count est gardé pour les vérifications, pas pour l'entraînement.
    basic_out = basic[
        ["name", *OLD_METRICS, "bug_count", "severity_label"]
    ].rename(columns={"name": "class_name"})

    validation_out = validation[
        ["Long Class Name", *NEW_METRICS, "bug_count", "severity_label"]
    ].rename(columns={"Long Class Name": "class_name"})

    full_out = full[
        ["Long Class Name", *OLD_METRICS, *NEW_METRICS,
         "bug_count", "severity_label"]
    ].rename(columns={"Long Class Name": "class_name"})

    for frame in (basic_out, validation_out, full_out):
        frame.insert(0, "project_version", version)

    return basic_out, validation_out, full_out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prépare les jeux de données de la Phase 1."
    )

    source = parser.add_mutually_exclusive_group(required=True)

    source.add_argument(
        "--zip",
        type=Path,
        help="Chemin vers le fichier bug_not_binarized.zip",
    )

    source.add_argument(
        "--data-dir",
        type=Path,
        help="Chemin vers le dossier bug_not_binarized déjà extrait",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("prepared_data"),
        help="Dossier où enregistrer les résultats (par défaut : prepared_data)",
    )

    args = parser.parse_args()

    temp_dir = None

    try:
        if args.zip:
            if not args.zip.is_file():
                raise FileNotFoundError(
                    f"Fichier ZIP introuvable : {args.zip}"
                )

            temp_dir = tempfile.TemporaryDirectory(prefix="phase1_severity_")

            with zipfile.ZipFile(args.zip, "r") as archive:
                bad_member = archive.testzip()

                if bad_member:
                    raise ValueError(
                        f"Le fichier ZIP contient une erreur : {bad_member}"
                    )

                archive.extractall(temp_dir.name)

            search_base = Path(temp_dir.name)

        else:
            if not args.data_dir.is_dir():
                raise FileNotFoundError(
                    f"Dossier de données introuvable : {args.data_dir}"
                )

            search_base = args.data_dir

        root = find_dataset_root(search_base)

        basic_files = files_by_version(root / "basic_dataset", "basic")
        validation_files = files_by_version(
            root / "validation_dataset", "validation"
        )
        full_files = files_by_version(root / "full_dataset", "full")

        versions = sorted(
            set(basic_files) & set(validation_files) & set(full_files)
        )

        if not versions:
            raise ValueError(
                "Aucune version commune aux trois dossiers n'a été trouvée."
            )

        if not (
            set(basic_files) == set(validation_files) == set(full_files)
        ):
            raise ValueError(
                "Les trois dossiers ne contiennent pas les mêmes versions de projets."
            )

        basic_frames = []
        validation_frames = []
        full_frames = []

        for version in versions:
            print(f"Préparation de {version}...")

            basic_df, validation_df, full_df = prepare_one_version(
                version,
                basic_files[version],
                validation_files[version],
                full_files[version],
            )

            basic_frames.append(basic_df)
            validation_frames.append(validation_df)
            full_frames.append(full_df)

        basic_all = pd.concat(basic_frames, ignore_index=True)
        validation_all = pd.concat(validation_frames, ignore_index=True)
        full_all = pd.concat(full_frames, ignore_index=True)

        # Création des quatre configurations de métriques.
        configurations = {
            "01_traditional_20_metrics.csv": (basic_all, OLD_METRICS),
            "02_new_10_metrics.csv": (validation_all, NEW_METRICS),
            "03_selected_26_metrics.csv": (
                full_all, [*OLD_METRICS, *SELECTED_NEW_METRICS]
            ),
            "04_all_30_metrics.csv": (full_all, [*OLD_METRICS, *NEW_METRICS]),
        }

        args.output.mkdir(parents=True, exist_ok=True)

        summary_rows = []

        for filename, (source_df, feature_columns) in configurations.items():
            output_columns = [
                "project_version",
                "class_name",
                *feature_columns,
                "bug_count",
                "severity_label",
            ]

            prepared = source_df[output_columns].copy()

            prepared.to_csv(
                args.output / filename,
                index=False,
                encoding="utf-8-sig",
            )

            for label in EXPECTED_LABELS:
                summary_rows.append({
                    "dataset": filename,
                    "severity_label": label,
                    "class_count": int(
                        (prepared["severity_label"] == label).sum()
                    ),
                    "missing_feature_values": int(
                        prepared[feature_columns].isna().sum().sum()
                    ),
                    "total_classes": len(prepared),
                    "number_of_metrics": len(feature_columns),
                })

        summary = pd.DataFrame(summary_rows)

        summary.to_csv(
            args.output / "summary_by_configuration.csv",
            index=False,
            encoding="utf-8-sig",
        )

        # Création du rapport de préparation.
        lines = [
            "RAPPORT DE PREPARATION DES DONNEES - PHASE 1",
            "============================================",
            f"Archive utilisée : {args.zip.name}",
            f"Nombre de versions de projets : {len(versions)}",
            f"Nombre total de classes par configuration : {len(basic_all)}",
            "",
            "",
            "Les valeurs manquantes des métriques sont signalées ici.",
            "Elles seront remplacées pendant les expériences, à partir des données d'entraînement de chaque fold.",
            "",
            "Résultats des quatre configurations :",
        ]

        for filename, (source_df, feature_columns) in configurations.items():
            distribution = source_df["severity_label"].value_counts().reindex(
                EXPECTED_LABELS, fill_value=0
            )

            missing_features = int(
                source_df[feature_columns].isna().sum().sum()
            )

            lines.append(
                f"- {filename} : {len(source_df)} classes, "
                f"{len(feature_columns)} métriques, "
                f"{missing_features} valeurs manquantes ; "
                f"HEALTHY={distribution['HEALTHY']}, "
                f"SLIGHTLY_DEFECTED={distribution['SLIGHTLY_DEFECTED']}, "
                f"SERIOUSLY_DEFECTED={distribution['SERIOUSLY_DEFECTED']}"
            )

        lines += [
            "",
        ]

        (args.output / "preparation_report.txt").write_text(
            "\n".join(lines),
            encoding="utf-8",
        )

        print("\nPREPARATION TERMINEE")
        print(f"Nombre de versions : {len(versions)}")
        print(f"Nombre de classes par configuration : {len(basic_all)}")
        print(f"Dossier des résultats : {args.output.resolve()}")
        print(
            "Fichiers créés : 4 jeux de données CSV, "
            "un résumé et un rapport de préparation."
        )

    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


if __name__ == "__main__":
    main()
