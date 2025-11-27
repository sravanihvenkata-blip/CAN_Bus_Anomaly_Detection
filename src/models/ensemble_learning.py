"""
Applying Decision Tree supervised ML on the Anomaly Attack
data.
"""
import sys
import json
from typing import Any
from pathlib import Path
import pandas as pd
from sklearn.tree import DecisionTreeClassifier  # type: ignore
from sklearn.metrics import classification_report  # type: ignore
import joblib  # type: ignore

try:
    from ..utils import logger
    from ..utils import config_loader
    from .ensemble_learning_schema import \
        Evaluation, Features, DecisionTree, InputData, MainColumns, \
        OutPuts, Cfg
    from .pipeline_ensemble import PipelineCanBus
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.utils import logger
    from src.utils import config_loader
    from src.models.ensemble_learning_schema import \
        Evaluation, Features, DecisionTree, InputData, MainColumns, \
        OutPuts, Cfg
    from src.models.pipeline_ensemble import PipelineCanBus


BASE_DIR: Path = Path(__file__).resolve().parents[2]


class DecisionBranch:
    """
    Apply decision tree on the data.
    Ensures correct separation of features and labels.
    """
    def __init__(self, cfg: Cfg) -> None:
        self.cfg = cfg
        self.msg: str = ""

    def fit_decision_tree(self, train_df: pd.DataFrame) -> Any:
        """Train the decision tree model."""

        # Feature columns come from YAML (but without 'attack')
        feature_cols = self.cfg.features.features

        # Ensure label exists
        if "attack" not in train_df.columns:
            raise ValueError("train_df MUST contain an 'attack' column.")

        x_train: pd.DataFrame = train_df[feature_cols]
        y_train: pd.Series = train_df["attack"]

        class_weights: dict[int, float] = self._calculate_class_weight(y_train)

        dt_model = DecisionTreeClassifier(
            criterion=self.cfg.decision_tree.criterion,  # type: ignore
            max_depth=self.cfg.decision_tree.max_depth,  # type: ignore
            min_samples_split=self.cfg.decision_tree.min_samples_split,
            min_samples_leaf=max(self.cfg.decision_tree.min_samples_leaf, 50),
            random_state=self.cfg.decision_tree.random_state,
            class_weight=class_weights
        )

        self.msg = "\tTraining Decision Tree model...\n"
        dt_model.fit(x_train, y_train)
        self.msg += "\tTraining completed.\n"

        # Save model
        model_path = BASE_DIR / self.cfg.out_paths.model_save_path
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(dt_model, model_path)
        self.msg += f"\tModel saved to {model_path}\n"

        return dt_model

    def _calculate_class_weight(self, y_train: pd.Series) -> dict[int, float]:
        class_counts = y_train.value_counts()
        n_samples = len(y_train)
        n_classes = len(class_counts)

        weight_for_0 = n_samples / (n_classes * class_counts[0])
        weight_for_1 = n_samples / (n_classes * class_counts[1])

        minority_class_boost = 5.0

        class_weights = {
            0: weight_for_0,
            1: weight_for_1 * minority_class_boost
        }

        return class_weights

    def evaluate_decision_tree(self, test_df: pd.DataFrame, model) -> None:
        """Evaluate the model on a full dataframe."""

        feature_cols = self.cfg.features.features

        # As before, full df contains label
        x_test = test_df[feature_cols]
        y_test = test_df["attack"]

        y_pred = model.predict(x_test)
        report = classification_report(y_test, y_pred)

        self.msg = f"\tMetrics from Decision Tree ML model:\n{report}\n"


class CanBusEnsembleDetector:
    """Apply Decision tree on the data"""
    def __init__(self, cfg: Cfg, log: logger.logging.Logger
                 ) -> None:
        self.cfg = cfg
        self.log = log

    def execute_ensembles_models(self) -> None:
        """Call all"""
        pipe = PipelineCanBus(self.cfg, BASE_DIR, self.log)

        train_file_df, test_file_df = pipe.get_data_info()

        msg = (
            f'\tAttcks in "train" sample:\n{train_file_df['data_label']}\n'
            f'\tAttcks in "test" sample:\n{test_file_df['data_label']}\n')
        self.log.info(msg)

        train_df: pd.DataFrame = pipe.prepare_datasets(train_file_df)
        test_df: pd.DataFrame = pipe.prepare_datasets(test_file_df)
        self.make_decisions(test_df=test_df, train_df=train_df)

    def make_decisions(self, train_df: pd.DataFrame, test_df: pd.DataFrame
                       ) -> None:
        """Apply the Decision Tree on the data"""
        decision_branch = DecisionBranch(self.cfg)

        dt_model = decision_branch.fit_decision_tree(train_df)

        for label, group_df in test_df.groupby('data_label'):
            decision_branch.evaluate_decision_tree(group_df, dt_model)
            self.log.info(
                f"\tEvaluating on attack type: {label}\n{decision_branch.msg}")


def set_cfg(cfg_dict: dict[str, Any]) -> Cfg:
    """
    Convert a raw config dictionary (e.g., loaded from YAML)
    into a fully validated Cfg object.
    """
    # Build each section explicitly
    data = InputData(**cfg_dict["data"])
    decision_tree = DecisionTree(**cfg_dict["decision_tree"])
    features = Features(features=cfg_dict["features"])
    evaluation = Evaluation(**cfg_dict["evaluation"])
    out_paths = OutPuts(**cfg_dict["out_paths"])
    main_columns = MainColumns(main_columns=cfg_dict["main_columns"])

    return Cfg(
        data=data,
        decision_tree=decision_tree,
        features=features,
        evaluation=evaluation,
        out_paths=out_paths,
        main_columns=main_columns,
    )


def main(cfg_file: str, log: logger.logging.Logger) -> None:
    """Self explanetory"""
    required_key = [
        'data', 'main_columns', 'decision_tree', 'features',
        'evaluation', 'out_paths']
    cfg_raw: dict[str, Any] = config_loader.get_config(
        log=log, required_keys=required_key, f_name=cfg_file)
    log.info(json.dumps(cfg_raw, indent=4))
    cfg: Cfg = set_cfg(cfg_raw)
    dt_modeling = CanBusEnsembleDetector(cfg=cfg, log=log)
    dt_modeling.execute_ensembles_models()


if __name__ == '__main__':
    main(cfg_file='ensemble_learning',
         log=logger.setup_logger('ensemble_learning.log')
         )
