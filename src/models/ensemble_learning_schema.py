"""Schema for the decision tree model"""

from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field

import numpy as np


class Metrics(BaseModel):
    """Metrics of the model"""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    accuracy: float
    precision: float | np.ndarray
    recall: float | np.ndarray
    f1: float | np.ndarray
    confusion_matrix: np.ndarray


class Evaluation(BaseModel):
    """Supervised evaluation metrics"""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    test_split_ratio: float
    shuffle: bool
    stratify: bool
    metrics: list[str] = Field(default_factory=list)


class Features(BaseModel):
    """Feature engineering configuration"""
    features: list[str] = Field(default_factory=list)


class DecisionTree(BaseModel):
    """Decision Tree model configuration"""
    name: str
    criterion: str
    max_depth: None | int
    min_samples_split: int
    min_samples_leaf: int
    max_features: None | float
    random_state: int


class XGBoostModel(BaseModel):
    """XGBoost model configuration"""
    name: str
    n_estimators: int
    max_depth: int
    learning_rate: float
    subsample: float
    colsample_bytree: float
    gamma: float
    min_child_weight: int
    random_state: int
    scale_pos_weight: float
    objective: str
    eval_metric: str
    use_label_encoder: bool


class InputData(BaseModel):
    """Data input configuration"""
    base_path: Path
    data_format: str
    sets: list[Path] = Field(default_factory=list)
    test: list[Path] = Field(default_factory=list)
    train: list[Path] = Field(default_factory=list)


class MainColumns(BaseModel):
    """olumns to keep from the raw CAN data"""
    main_columns: list[str] = Field(default_factory=list)


class OutPuts(BaseModel):
    """Output paths"""
    model_save_path: Path
    results_path: Path
    figure_path: Path
    fig_format: str


class Cfg(BaseModel):
    """Configuration of the model"""
    data: InputData
    decision_tree: DecisionTree
    xgboost: XGBoostModel
    features: Features
    out_paths: OutPuts
    main_columns: MainColumns
    evaluation: Evaluation
