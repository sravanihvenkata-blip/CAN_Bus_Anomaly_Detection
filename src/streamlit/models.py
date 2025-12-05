"""Presenting the models"""

from pathlib import Path

from enum import Enum
import pandas as pd

from models_overview_chalenges import display_models_overview, \
    display_models_challenges_and_limitations
from models_supervised import supervised_models
from models_unsupervised import unsupervised_models
from presenter import presenter

import streamlit as st


class MLTypes(Enum):
    """ML types"""
    SUPERVIZ = 'Supervised ML'
    UNSUPERVIZ = 'Unsupervised ML'
    NONE = None


def _configure_page() -> None:
    st.set_page_config(page_title="Models", page_icon=None)


def _display_title() -> None:
    st.title("Model")


def _intro() -> None:
    if 'current_slide' not in st.session_state:
        st.session_state.current_slide = 0

    base = Path(__file__).resolve().parents[0]

    slides_dir = base / "slides"

    slide_files = sorted(list(slides_dir.glob("ml-models*.png")))
    presenter(slides=slide_files)


def _model_selection(
        train_df: pd.DataFrame | None, test_df: pd.DataFrame | None) -> None:
    """The selections for the models"""
    pages = [page.value for page in MLTypes]
    page = st.radio('**ML type**',
                    pages,
                    key='model_page_selector',
                    horizontal=True,
                    index=None,
                    label_visibility='collapsed',
                    )

    page_handlers = {
        MLTypes.SUPERVIZ.value: supervised_models,
        MLTypes.UNSUPERVIZ.value: \
            lambda: unsupervised_models(train_df, test_df) if \
                (train_df is not None) and (test_df is not None) else None,
    }

    if page in page_handlers:
        page_handlers[page]()


def models(train_df: pd.DataFrame | None, test_df: pd.DataFrame | None
           ) -> None:
    """Model selections"""
    _configure_page()
    _display_title()
    # display_models_overview()
    # display_models_challenges_and_limitations()
    _intro()
    st.markdown("---")
    _model_selection(train_df, test_df)


if __name__ == '__main__':
    models(None, None)
