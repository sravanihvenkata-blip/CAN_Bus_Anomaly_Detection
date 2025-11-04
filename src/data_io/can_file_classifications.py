"""
Module for classifications a list of files based on:
    - TF-IDF
"""

import sys
from pathlib import Path
from typing import Any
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


def classify_from_path(paths: list[Path]) -> pd.DataFrame:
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
    records: list[dict[str, Any]] = []

    for p in paths:
        try:
            idx = p.parts.index("can-train-and-test")
            subdirs = p.parts[idx + 1:]
        except ValueError:
            subdirs = p.parts

        set_name = subdirs[0] if len(subdirs) > 0 else None
        test_name = subdirs[1] if len(subdirs) > 1 else None

        if test_name and test_name.startswith("test_"):
            tokens = test_name.split("_")
            test_num = tokens[1]
            vehicle = tokens[2]
            attack = tokens[3]
            category = "_".join(tokens[2:])
        elif test_name and test_name.startswith("train_"):
            test_num, vehicle, attack, category = \
                "train", None, None, "attack_free"
        else:
            test_num, vehicle, attack, category = None, None, None, None

        records.append({
            "path": p,
            "set": set_name,
            "test_type": test_num,
            "vehicle": vehicle,
            "attack_type": attack,
            "category": category
        })

    return pd.DataFrame(records)
