"""
The superivsed models

"""

import re
from pathlib import Path
from enum import Enum

import pandas as pd
from presenter import presenter  # type: ignore

import streamlit as st


class SupervisedModels(Enum):
    """Studied models"""
    DT = 'Decision Tree'
    XGB = 'XGBoost'
    SVM = 'Support Vector Machines'
    NONE = None


class SubPages(Enum):
    """sub pages for eavery main model"""
    FEATURE = 'Features'
    PARAM = 'Parameters'
    NONE = None


class FileAttack(Enum):
    """Type of the attack in the files"""
    DOS = 'DoS'
    FORCE = 'Fuzzy (Force)'
    STANDSTILL = 'Fuzzy (Standstill)'
    RPM = 'Fuzzy (Rpm)'


def _intro() -> None:

    base = Path(__file__).resolve().parents[0]
    slides_dir = base / "slides"

    slide_files = sorted(list(slides_dir.glob("supervised*.png")))

    presenter(slides=slide_files, ran_seed=377, length=17)


def _dt_features() -> None:
    st.header('Selected Features')
    st.markdown("""
    - **CAN ID**: `can_id`, `can_id_prev1`, `can_id_prev2`, `can_id_prev3`
    - **Time**: `timestamp`, `delta_t`, `iat_std`, `iat_mean`
    - **Payload**: `data0` through `data7`
    - **Frequency**: `can_id_freq`
    - **Metadata**:
        `set`, `scenario_category`, `vehicle_type`,
        `attack_scenario`, `data_label`, `file_attack`
    """)


def _dt_params() -> None:
    st.header('Parameters')
    col1, col2 = st.columns(2)
    with col1:
        st.selectbox("Criterion", ['gini', 'entropy'], key='dt_criterion')
        st.slider("Max Depth", 1, 20, 5, key='dt_max_depth')
        st.slider("Min Samples Split", 2, 20, 2, key='dt_min_samples_split')
    with col2:
        st.slider("Min Samples Leaf", 1, 20, 1, key='dt_min_samples_leaf')
        st.number_input("Random State", value=42, key='dt_random_state')


def _decision_tree() -> None:
    """The DT sections"""
    pages = [page.value for page in SubPages]
    page = st.radio("**Decision Tree**",
                    pages,
                    key='dt_model_page',
                    horizontal=True,
                    label_visibility='collapsed',
                    index=None,
                    )
    page_handlers = {
        SubPages.FEATURE.value: _dt_features,
        SubPages.PARAM.value: _dt_params,
    }

    if page in page_handlers:
        page_handlers[page]()


def _xgboost() -> None:
    pages = [page.value for page in SubPages]
    page = st.radio("**XGBoost**",
                    pages,
                    key='xgb_model_page',
                    horizontal=True,
                    label_visibility='collapsed',
                    index=None,
                    )
    page_handlers = {
        SubPages.FEATURE.value: _dt_features,
        SubPages.PARAM.value: _dt_params,
    }

    if page in page_handlers:
        page_handlers[page]()


def _svm() -> None:
    pages = [page.value for page in SubPages]
    page = st.radio("**SVM**",
                    pages,
                    key='svm_model_page',
                    horizontal=True,
                    label_visibility='collapsed',
                    index=None,
                    )
    page_handlers = {
        SubPages.FEATURE.value: _dt_features,
        SubPages.PARAM.value: _dt_params,
    }

    if page in page_handlers:
        page_handlers[page]()


def _parse_results_log(log_text: str) -> pd.DataFrame:
    """Parses the raw log text into a structured DataFrame."""
    records = []
    # Split the log into individual report blocks
    report_blocks = re.split(r"INFO: \[ensemble_learning.*?\n", log_text)

    for block in report_blocks:
        if not block.strip():
            continue

        model_match = re.search(r"Evaluating on attack type: (\w+)", block)
        attack_type = model_match.group(1) if model_match else "Unknown"

        model_name = "Decision Tree" if "Decision Tree" in block else "XGBoost"

        class_1_match = re.search(
            r"\s+1\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)", block)
        if class_1_match:
            precision, recall, f1_score, _ = class_1_match.groups()
        else:
            precision, recall, f1_score, _ = 0, 0, 0, 0

        # Extract overall accuracy
        accuracy_match = re.search(r"accuracy\s+([\d.]+)", block)
        accuracy = accuracy_match.group(1) if accuracy_match else 0

        records.append({
            "Model": model_name,
            "Attack Type": attack_type.capitalize(),
            "Precision": float(precision),
            "Recall": float(recall),
            "F1-Score": float(f1_score),
            "Accuracy": float(accuracy)
        })

    return pd.DataFrame(records)


def _show_results_page() -> None:
    """Displays the parsed model results in charts and tables."""
    st.title("Model Performance Results")
    base = Path(__file__).resolve().parents[0]
    result_dir = base / "results"
    results_log = result_dir / "supervised_models"

    raw_log = ''
    try:
        with open(results_log, 'r', encoding='utf8') as res:
            raw_log = res.read()
    except (FileExistsError, FileExistsError) as err:
        st.error(f'The results file "{results_log}" is not accessible: {err}')
    df = _parse_results_log(raw_log)

    metric = st.selectbox(
        "Select a metric to compare:",
        ["F1-Score", "Recall", "Precision", "Accuracy"]
    )

    label_map = {
        'Dos': 'DoS',
        'Force': 'Fuzzy (Force)',
        'Standstill': 'Fuzzy (Standstill)',
        'Rpm': 'Fuzzy (Rpm)'}
    df["Attack Type"] = (df["Attack Type"]
                         .map(label_map)
                         .fillna(df["Attack Type"]))
    st.subheader(f"Comparison of {metric}")

    chart_df = df.pivot(index='Attack Type', columns='Model', values=metric)

    st.bar_chart(chart_df)

    st.subheader("Detailed Results Table")

    display_df = df.copy()
    for col in ["Precision", "Recall", "F1-Score", "Accuracy"]:
        display_df[col] = display_df[col].map(lambda x: f"{x:.2f}")

    st.dataframe(display_df, width='stretch')


def _models_selection() -> None:
    pages = [page.value for page in SupervisedModels]
    page = st.radio("**Applied Supervised Models**",
                    pages,
                    key='uupervised_model_page',
                    horizontal=True,
                    label_visibility='collapsed',
                    index=None,
                    )

    page_handlers = {
        SupervisedModels.DT.value: _decision_tree,
        SupervisedModels.XGB.value: _xgboost,
        SupervisedModels.SVM.value: _svm,
    }
    if page in page_handlers:
        page_handlers[page]()


def supervised_models() -> None:
    """supervised models used in the training"""
    intro_check = st.checkbox('Introduction', key='Intro_Supervised_Models')
    model_check = st.checkbox('Models', key='Supervised_Models')
    result_check = st.checkbox('Results', key='Supervised_Results')
    if intro_check:
        _intro()
    if model_check:
        _models_selection()
    if result_check:
        _show_results_page()
