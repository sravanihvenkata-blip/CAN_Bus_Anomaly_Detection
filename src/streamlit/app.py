"""
Streamlit app for the final presentation
"""

from pathlib import Path
from typing import Callable

import pandas as pd

from welcome import welcome  # type: ignore
from project_intro import project_intro  # type: ignore
from introduction import introduction  # type: ignore
from conclusion import conclusion  # type: ignore
from feature_data_loading import load_data  # type: ignore
from features import featuers  # type: ignore
from models import modeller  # type: ignore

import streamlit as st


BASE_PATH = Path(__file__).resolve().parents[2]
DATA_BASE_PATH = BASE_PATH / Path("data/final_dataset")


def _configure_app() -> None:
    st.set_page_config(
        page_title="CAN Bus Anomaly Detection",
        layout="wide",
        initial_sidebar_state="expanded")


def mk_pages(pages: list[str]) -> str:
    """Make three pages"""
    return st.sidebar.radio("Table of Contents", pages)


def main() -> None:
    """Self explanatory"""
    test_df: pd.DataFrame | None
    train_df: pd.DataFrame | None
    train_df, test_df = load_data(DATA_BASE_PATH)

    _configure_app()

    pages: dict[str, Callable] = {
        "Welcome!": welcome,
        "Project Intro": project_intro,
        "CanBus": introduction,
        "Features": lambda: featuers(train_df, test_df),
        "Modeling & Results": lambda: modeller(train_df, test_df),
        "Conclusions": conclusion
    }

    page: str = mk_pages(list(pages.keys()))

    st.markdown("---")

    if page in pages:
        pages[page]()


if __name__ == '__main__':
    main()
