"""
Module for classifications a list of files based on:
    - TF-IDF
"""

import re
import sys
import json
from pathlib import Path
from textwrap import dedent
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import pandas as pd
import numpy as np

try:
    from ..utils import logger
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.utils import logger

pd.set_option("display.max_colwidth", None)


class TFIDFClassication:
    """classification of the data based on TFIDF model"""

    def __init__(self,
                 log: logger.logging.Logger
                 ) -> None:
        self.log = log

    def vectorize(self, path_files: list[Path]) -> pd.DataFrame:
        """Initiate the vectorizations of the data"""
        files = [self.tokenize_path(item) for item in path_files]

        vectorizer = TfidfVectorizer(
            analyzer='char',
            ngram_range=(3, 6),
            lowercase=True
        )
        x = vectorizer.fit_transform(files)
        svd = TruncatedSVD(n_components=50, random_state=42)
        x_reduced = svd.fit_transform(x)

        n_clusters = self._get_best_k(x_reduced)

        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        labels = kmeans.fit_predict(x_reduced)

        meta_df = pd.DataFrame({
                               "path": files,
                               "cluster": labels
                               })
        meta_df['path'] = meta_df['path'].apply(self.detokenize_path)
        meta_msg: str = ''
        for c in sorted(meta_df["cluster"].unique()):
            meta_msg += f"\nCluster {c}:"
            meta_msg += str(meta_df.loc[meta_df["cluster"] == c, "path"])
        self.log.info(meta_msg)
        return meta_df

    def _get_best_k(self, x_reduced: np.ndarray) -> int:
        """
        Calculate Silhouette score, which measures how well
        each point fits into its assigned cluster vs. other
        clusters.
        It ranges roughly from -1 to +1:
            > 0.5 → strong, well-separated clusters
            0.25–0.5 → moderately meaningful structure
            < 0.2 → weak or overlapping clusters

        Returns:
            int: Optimal number of clusters with highest
            silhouette score
        """
        scores: dict[int, float] = \
            self._calculate_silhouette_scores(x_reduced)
        if not scores:
            self.log.warning(
                "No valid silhouette scores computed, using default k=6")
            return 6

        best_k = max(scores.keys(), key=lambda k: scores[k])
        best_score = scores[best_k]

        self.log.info(
            f"Best k={best_k} with silhouette_score={best_score:.4f}")

        sorted_scores = sorted(
            scores.items(), key=lambda x: x[1], reverse=True)[:3]

        best_k_msg: str = ''
        best_k_msg += "Top 3 k values:\n"

        for k, score in sorted_scores:
            best_k_msg += f"\t  k={k}: {score:.4f}\n"
        self.log.info(best_k_msg)

        return best_k

    def _calculate_silhouette_scores(self, x_reduced: np.ndarray
                                     ) -> dict[int, float]:
        scores: dict[int, float] = {}
        max_k = min(28, x_reduced.shape[0] - 1)
        score_msg: str = ''
        for n in range(2, max_k):
            try:
                km = KMeans(n_clusters=n, random_state=42, n_init=10)
                labels = km.fit_predict(x_reduced)
                score = silhouette_score(x_reduced, labels)
                scores[n] = float(score)
                score_msg += f"\tk={n}: silhouette_score={score:.4f}\n"
            except (ValueError, RuntimeError) as e:
                score_msg += f"Failed to compute k={n}: {e}"
                continue
        self.log.info(score_msg)
        return scores

    @staticmethod
    def tokenize_path(path: Path) -> str:
        """breaks paths into token"""
        parts = list(path.parts)
        name = path.stem.replace('-', ' ')
        return ' '.join(parts[-5:] + [name])

    @staticmethod
    def detokenize_path(tokenized: str) -> str:
        """
        Approximate reverse of tokenize_path().
        Rebuilds a path string from the last 5 directory
        tokens + name tokens and returns it as a str to be
        compatible with pandas.Series.apply return types.
        """
        tokens = tokenized.split()

        # Separate directory-like parts and filename tokens
        dir_parts = tokens[:4]
        name_tokens = tokens[4]

        base_dir = Path(__file__).resolve().parents[2]

        reconstructed = base_dir /\
            "data/processed/can-train-and-test" / Path(*dir_parts) /\
            name_tokens

        return str(reconstructed)


def classify_from_path(paths: list[Path], log: logger.logging.Logger,
                       check_attack: bool = True
                       ) -> pd.DataFrame:
    """
    Classify the files manually based on the names of dirs
    the dirs are catagorized as:
    tree -d data/processed/can-train-and-test/
        data/processed/can-train-and-test/
        ├── set_01
        │   ├── test_01_known_vehicle_known_attack
        │   ├── test_02_unknown_vehicle_known_attack
        │   ├── test_03_known_vehicle_unknown_attack
        │   ├── test_04_unknown_vehicle_unknown_attack
        │   └── train_01
        ├── set_02
        │   ├── test_01_known_vehicle_known_attack
        │   ├── test_02_unknown_vehicle_known_attack
        │   ├── test_03_known_vehicle_unknown_attack
        │   ├── test_04_unknown_vehicle_unknown_attack
        │   └── train_01
        ├── set_03
        │   ├── test_01_known_vehicle_known_attack
        │   ├── test_02_unknown_vehicle_known_attack
        │   ├── test_03_known_vehicle_unknown_attack
        │   ├── test_04_unknown_vehicle_unknown_attack
        │   └── train_01
        └── set_04
            ├── test_01_known_vehicle_known_attack
            ├── test_02_unknown_vehicle_known_attack
            ├── test_03_known_vehicle_unknown_attack
            ├── test_04_unknown_vehicle_unknown_attack
            └── train_01

        25 directories
    """
    records: list[dict[str, str | Path | int | None]] = []
    patterns = {
        'set': r'(?i)set_(\d+)',
        'category': r'(?i)(test_\d+|train_\d+)',
        'vehicle': r'(?i)(known|unknown)_vehicle',
        'attack_scenario': r'(?i)(known|unknown)_attack',
        'data_label': (
            r'(?i)(DoS|force-neutral|rpm|standstill|double|'
            r'fuzzing|interval|speed|systematic|triple|'
            r'accessory|attack-free)(?=-\d)'),
        }

    for p in paths:
        results: dict[str, str | None] = {}
        for key, pattern in patterns.items():
            match_i = re.search(pattern, str(p))
            if match_i:
                results[key] = match_i.group(0).lower()
            else:
                results[key] = None

        attack: str = "unknown"
        n_rows: int | str = "unknown"

        if check_attack:
            attack, n_rows = _check_attack(p, log)

        records.append({
            'path': p,
            'set': results.get('set'),
            'category': results.get('category'),
            'vehicle': results.get('vehicle'),
            'attack_scenario': results.get('attack_scenario'),
            'data_label': results.get('data_label'),
            'attack': attack,
            'n_rows': n_rows
        })

    return pd.DataFrame(records)


def _check_attack(path: Path, log: logger.logging.Logger
                  ) -> tuple[str, int | str]:
    """read the files and check if they are attacked or not"""
    try:
        df = pd.read_parquet(path, columns=["attack"])
        n_rows = df.shape[0]
    except (FileExistsError, FileNotFoundError, IOError, KeyError) as err:
        log.error(f"Error in reading: '{path}' with error:\n{err}\n")
        return "unknown", "unknown"

    if (df["attack"] == 1).any():
        del df
        return "attacked", n_rows

    return "attack-free", n_rows


def filter_selected_files(
        df: pd.DataFrame,
        selected_files: dict[str, list[str] | dict[str, list[str]]],
        log: logger.logging.Logger
        ) -> pd.DataFrame:
    """
    Filter the provided DataFrame to keep only rows that
    match the selections stored in self.selected_files.
    Parameters

    df : pd.DataFrame
        Input DataFrame to be filtered. Must contain the
        columns:
        'set', 'vehicle', 'attack_scenario', 'data_label',
        'attack', 'category'.

    Returns
    -------
    pd.DataFrame
            A filtered view of df containing only rows
            that match all selection lists in
            self.selected_files.
    """

    sel = selected_files

    cat_sel = sel.get("category", [])
    if isinstance(cat_sel, dict):
        train = cat_sel.get("train", [])
        test = cat_sel.get("test", [])
        categories = list(train) + list(test)
    else:
        categories = list(cat_sel)
    categories = [item.lower() for item in categories]
    try:
        return df[
            df["set"].isin(sel["set"])
            & df["vehicle"].isin(sel["vehicle"])
            & df["attack_scenario"].isin(sel["attack_scenario"])
            & df["data_label"].isin(sel["data_label"])
            & df["attack"].isin(sel["attack"])
            & df["category"].isin(categories)
        ]
    except KeyError as kerr:
        log.error("Error! Failed to select the files based on"
                  f" the key provided\n{kerr}\n")
        return pd.DataFrame()


def dump_yaml(file_df: pd.DataFrame, sel_df: pd.DataFrame,
              selected_files: dict[str, list[str] | dict[str, list[str]]],
              log: logger.logging.Logger
              ) -> None:
    """Log the information about the selection process in
    a clear format."""

    config_str = json.dumps(selected_files, indent=6)
    ignore_cols = ['path', 'n_rows']
    file_unique_str = \
        repr(file_df.drop(ignore_cols, axis=1).apply(lambda x: x.unique()))
    sel_unique_str = \
        repr(sel_df.drop(ignore_cols, axis=1).apply(lambda x: x.unique()))
    all_file_nr_rows: int = file_df["n_rows"].sum(skipna=True)
    sel_file_nr_rows: int = sel_df["n_rows"].sum(skipna=True)

    msg = dedent(f"""
        **********************************************************
        Provided key for the file selection:
        {config_str}

        Unique values available from all the files (file_df):\n
        {file_unique_str}
        With the shape: {file_df.shape}
        with total number of rows: {all_file_nr_rows}

        The final selected DataFrame (sel_df) has the following
        unique values:\n
        {sel_unique_str}
        With the shape: {sel_df.shape}
        with total number of rows: {sel_file_nr_rows}
        **********************************************************
        """).strip()

    log.info(msg)
