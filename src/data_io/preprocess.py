"""
Preprocessing the data
statistics and visulisations
"""

import sys
from pathlib import Path
from typing import Any
import pandas as pd


try:
    from ..utils import config_loader as cfg_loader
    from .validate_can import run_validate as can
    from .validate_otids import run_validate as otids
    from ..utils import logger
    from . import tools_preprocess as tools
    from . import schemas
    from .can_file_classifications import TFIDFClassication as tfidc
    from .can_file_classifications import classify_from_path, \
        filter_selected_files, dump_yaml
    from .eda_can_data import FileLevelAnalysis, CanStats, PlotCanStats
    from .can_time_series_analysis import TimeAnalysis
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.data_io.validate_can import run_validate as can
    from src.data_io.validate_otids import run_validate as otids
    from src.utils import config_loader as cfg_loader
    from src.utils import logger
    from src.data_io import schemas
    import src.data_io.tools_preprocess as tools
    from src.data_io.can_file_classifications import TFIDFClassication as tfidc
    from src.data_io.can_file_classifications import classify_from_path, \
        filter_selected_files, dump_yaml
    from src.data_io.eda_can_data import FileLevelAnalysis, CanStats, \
        PlotCanStats
    from src.data_io.can_time_series_analysis import TimeAnalysis


def process_otids(
        files: list[Path], log: logger.logging.Logger) -> list[pd.DataFrame]:
    """Preprocessing OTIDS"""
    log.info(f"{"OTIDS data":-^80}")
    otidsst = schemas.OTIDSStats()
    df_list: list[pd.DataFrame] = []
    for f_i in files:
        df = pd.read_parquet(f_i)
        path = str(tools.get_short_path(f_i, n_parts=2))
        otidsst.head5_dict[path] = df.head(5)
        otidsst.shape_dict[path] = df.shape
        otidsst.duplicate_sum[path] = int(df.duplicated().sum())
        # Time sanity
        otidsst.time_sanity[path] = df['Timestamp'].is_monotonic_increasing
        otidsst.time_describe[path] = df["Timestamp"].diff().describe()
        otidsst.can_id_unique[path] = df['CAN_ID'].nunique()
        df_list.append(df)
        del df
    tools.dump_otids_stats(otidsst, log)
    return df_list


def process_merge_otids(df_list: list[pd.DataFrame], cfg: dict[str, Any],
                        log: logger.logging.Logger
                        ) -> pd.DataFrame:
    """log the info of the concatenated df """
    df_all = pd.concat(df_list, ignore_index=True)
    label_counts = df_all["label"].value_counts().sort_index()
    label_props = df_all["label"].value_counts(normalize=True).sort_index()
    log.info(f"OTIDS label proportions:\n{label_props}")
    tools.visualize_label_distribution(label_counts, cfg, log)
    return df_all


def process_can(files: list[Path], cfg: dict[str, Any],
                log: logger.logging.Logger, do_classify: bool = False,
                do_file_level: bool = False
                ) -> None:
    """Preprocessing can data for unsupervised part"""
    if do_classify:
        vec_files = tfidc(log)
        vec_files.vectorize(path_files=files)
    else:
        file_df: pd.DataFrame = classify_from_path(paths=files, log=log)
        sel_df = filter_selected_files(df=file_df,
                                       selected_files=cfg['selection'],
                                       log=log)
        dump_yaml(file_df=file_df,
                  sel_df=sel_df,
                  selected_files=cfg['selection'],
                  log=log)
        time_analysis = TimeAnalysis(
            fig_path=cfg["figure_path"],
            fig_extension=cfg["fig_format"],
            log=log)
        time_df: pd.DataFrame = time_analysis.time_analyzer(sel_df)

        if do_file_level:
            file_check = FileLevelAnalysis(fig_path=cfg["figure_path"],
                                           fig_extension=cfg["fig_format"],
                                           log=log)
            file_check.analyze_file_level(file_df)

            mini_stats = CanStats(log)
            stats_df: pd.DataFrame = \
                mini_stats.mini_preprocessing(file_df=file_df)
            if stats_df.dropna().empty:
                return None
            plots = PlotCanStats(fig_path=cfg["figure_path"],
                                 fig_extension=cfg["fig_format"],
                                 log=log)
            plots.plot_stats(stats_df)

def run_processed(log: logger.logging.Logger,
                  do_validations: bool = False,
                  do_otids: bool = True,
                  do_can: bool = True
                  ) -> None:
    """Run all the processing"""
    if do_validations:
        otids(log=log)
        can(log=log, do_validation=False)
    required_keys = \
        ["base", "subsets", "data_format", "figure_path", "fig_format"]
    cfg = cfg_loader.get_config(log, required_keys, "preprocessing")
    catalog: dict[str, list[Path]] = tools.mk_catalog(cfg)
    if do_otids:
        df_list: list[pd.DataFrame] = process_otids(catalog["OTIDS"], log)
        process_merge_otids(df_list, cfg, log)
    if do_can:
        process_can(catalog["can-train-and-test"], cfg, log)


if __name__ == '__main__':
    run_processed(log=logger.setup_logger('preprocess.log'),
                  do_otids=False,
                  do_can=True)
