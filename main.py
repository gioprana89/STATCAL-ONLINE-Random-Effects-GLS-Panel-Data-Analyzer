
import math
import re
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan, het_white
from statsmodels.stats.outliers_influence import variance_inflation_factor, OLSInfluence
from statsmodels.stats.stattools import durbin_watson
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="STATCAL ONLINE - Random Effects GLS Panel Data Analyzer",
    page_icon="📈",
    layout="wide",
)


# =====================================================
# CONSTANTS
# =====================================================

APP_NAME = "STATCAL ONLINE"
APP_TITLE = "Random Effects GLS Panel Data Analyzer"
APP_UPDATED = "Last updated on June 18, 2026"
WEBSITE_URL = "https://statcal.com/"
STATCAL_ONLINE_URL = "https://statcal.com/statcal%20online.html"
TRAINING_DATA_URL = "https://drive.google.com/drive/folders/1Br92bprNlRG1ff1eNsURsuGjDZ-cbEjd?usp=sharing"

LOGO_PATH = Path("logo_statcal.png")
SAMPLE_DATA_PATH = Path("data keuangan.xlsx")
BRAND_COLOR = "1F4E79"

THEMES = {
    "White Publication": {
        "figure_facecolor": "white",
        "axes_facecolor": "white",
        "text_color": "#111111",
        "grid_color": "#D9D9D9",
        "spine_color": "#222222",
        "main_color": "#1F4E79",
        "accent_color": "#C55A11",
    },
    "Light Gray Editorial": {
        "figure_facecolor": "#F7F7F7",
        "axes_facecolor": "#FFFFFF",
        "text_color": "#111111",
        "grid_color": "#D0D0D0",
        "spine_color": "#333333",
        "main_color": "#2F4B7C",
        "accent_color": "#D45087",
    },
    "Warm Ivory Journal": {
        "figure_facecolor": "#FBF7EF",
        "axes_facecolor": "#FFFDF8",
        "text_color": "#1F1F1F",
        "grid_color": "#DDD4C4",
        "spine_color": "#3A3A3A",
        "main_color": "#0B3C49",
        "accent_color": "#F9A03F",
    },
    "Cool Blue Scientific": {
        "figure_facecolor": "#F3F7FB",
        "axes_facecolor": "#FFFFFF",
        "text_color": "#0B1F33",
        "grid_color": "#C8D6E5",
        "spine_color": "#1F4E79",
        "main_color": "#2166AC",
        "accent_color": "#B2182B",
    },
    "Dark Navy Presentation": {
        "figure_facecolor": "#0B1320",
        "axes_facecolor": "#111C2E",
        "text_color": "#FFFFFF",
        "grid_color": "#3B4A5F",
        "spine_color": "#B8C7D9",
        "main_color": "#3282B8",
        "accent_color": "#FFC000",
    },
}


# =====================================================
# CACHE UTILITIES
# =====================================================

@st.cache_data(ttl=3600, max_entries=20, show_spinner=False)
def read_excel_sheets(file_bytes: bytes) -> List[str]:
    excel_file = pd.ExcelFile(BytesIO(file_bytes))
    return excel_file.sheet_names


@st.cache_data(ttl=3600, max_entries=20, show_spinner=False)
def read_excel_file(file_bytes: bytes, sheet_name: str) -> pd.DataFrame:
    df = pd.read_excel(BytesIO(file_bytes), sheet_name=sheet_name)
    return clean_dataframe(df)


@st.cache_data(ttl=3600, max_entries=20, show_spinner=False)
def cached_prepare_model_data(
    df: pd.DataFrame,
    entity_col: str,
    time_col: str,
    dependent_col: str,
    independent_cols: Tuple[str, ...],
) -> pd.DataFrame:
    return prepare_model_data(df, entity_col, time_col, dependent_col, list(independent_cols))


@st.cache_data(ttl=3600, max_entries=20, show_spinner=False)
def cached_estimate_models(
    model_data: pd.DataFrame,
    independent_cols: Tuple[str, ...],
    fixed_effect_type: str,
):
    independent_cols_list = list(independent_cols)
    cem_model, cem_y, cem_X = fit_pooled_ols(model_data, independent_cols_list)
    fem_model, fem_X, dummy_columns = build_fe_design(model_data, independent_cols_list, fixed_effect_type)
    rem_model, rem_y, rem_X, rem_info = fit_random_effects_fgls(model_data, independent_cols_list)
    return cem_model, cem_y, cem_X, fem_model, fem_X, dummy_columns, rem_model, rem_y, rem_X, rem_info


# =====================================================
# GENERAL HELPERS
# =====================================================

def safe_streamlit_image(image_path: Path, width: int = 220) -> None:
    try:
        st.image(str(image_path), width=width)
    except Exception:
        st.markdown("### STATCAL")


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [re.sub(r"\s+", " ", str(col)).strip() for col in df.columns]
    df = df.dropna(how="all")

    unnamed_cols = [col for col in df.columns if str(col).lower().startswith("unnamed")]
    for col in unnamed_cols:
        if df[col].isna().all():
            df = df.drop(columns=[col])

    return df.reset_index(drop=True)


def make_arrow_safe_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    safe_df = df.copy()
    for col in safe_df.columns:
        if safe_df[col].dtype == "object":
            safe_df[col] = safe_df[col].astype(str).replace({"nan": "", "None": "", "NaT": ""})
    return safe_df


def to_numeric_series(series: pd.Series) -> pd.Series:
    """
    Convert a text or numeric series to numeric values.
    Supports comma separators, percent signs, parentheses for negative values,
    unicode minus signs, and K/M/B/T suffixes.
    """
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    text = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("−", "-", regex=False)
        .str.replace("—", "", regex=False)
        .str.strip()
    )

    text = text.replace({
        "": pd.NA,
        "nan": pd.NA,
        "None": pd.NA,
        "NaT": pd.NA,
        "-": pd.NA,
        "N/A": pd.NA,
        "NA": pd.NA,
        "n/a": pd.NA,
        "na": pd.NA,
    })

    def convert_value(value):
        if pd.isna(value):
            return np.nan

        value = str(value).strip()
        if not value:
            return np.nan

        negative = False
        if value.startswith("(") and value.endswith(")"):
            negative = True
            value = value[1:-1].strip()

        multiplier = 1.0
        last_char = value[-1:].lower()
        if last_char == "k":
            multiplier = 1_000.0
            value = value[:-1]
        elif last_char == "m":
            multiplier = 1_000_000.0
            value = value[:-1]
        elif last_char == "b":
            multiplier = 1_000_000_000.0
            value = value[:-1]
        elif last_char == "t":
            multiplier = 1_000_000_000_000.0
            value = value[:-1]

        value = value.replace("%", "").strip()

        try:
            number = float(value) * multiplier
            return -number if negative else number
        except Exception:
            return np.nan

    return text.map(convert_value)


def detect_numeric_columns(df: pd.DataFrame, min_valid_ratio: float = 0.50) -> List[str]:
    numeric_cols = []
    for col in df.columns:
        s = df[col]
        non_null = s.notna().sum()
        if non_null == 0:
            continue
        numeric_s = to_numeric_series(s)
        valid_ratio = numeric_s.notna().sum() / max(non_null, 1)
        if valid_ratio >= min_valid_ratio:
            numeric_cols.append(col)
    return numeric_cols


def sorted_unique_values(series: pd.Series) -> List:
    values = series.dropna().unique().tolist()
    try:
        return sorted(values)
    except Exception:
        return sorted(values, key=lambda x: str(x).lower())


def preferred_option(options: List[str], candidates: List[str], fallback_index: int = 0) -> int:
    for candidate in candidates:
        for idx, option in enumerate(options):
            if str(option).strip().lower() == candidate.lower():
                return idx
    return fallback_index


def default_cross_section_column(columns: List[str]) -> int:
    return preferred_option(columns, ["Perusahaan", "Company", "Firm", "Entity", "Kode", "Ticker"], 0)


def default_time_column(columns: List[str]) -> int:
    return preferred_option(columns, ["Tahun", "Year", "Time", "Period", "Periode"], 0)


def default_dependent_column(numeric_cols: List[str]) -> int:
    return preferred_option(numeric_cols, ["Net Income", "Return on Asset (ROA)", "Return on Equity (ROE)", "Total Assets"], 0)


def default_independent_columns(numeric_cols: List[str], dependent_col: str) -> List[str]:
    preferred_terms = [
        "Total Assets",
        "Total Liabilities",
        "Total Equity",
        "Earning per Share",
        "Return on Asset (ROA)",
        "Return on Equity (ROE)",
        "Debt to Asset Ratio (DAR)",
        "Debt to Equity Ratio (DER)",
    ]

    defaults = []
    for term in preferred_terms:
        for col in numeric_cols:
            if col != dependent_col and str(col).strip().lower() == term.lower() and col not in defaults:
                defaults.append(col)

    if defaults:
        return defaults[:3]

    return [col for col in numeric_cols if col != dependent_col][:3]


def format_numeric_df(df: pd.DataFrame, decimal_digits: int) -> pd.DataFrame:
    result = df.copy()
    for col in result.columns:
        if pd.api.types.is_numeric_dtype(result[col]):
            result[col] = result[col].round(decimal_digits)
    return result


def significance_decision(p_value: float, alpha: float) -> str:
    if pd.isna(p_value):
        return "Not available"
    return "Significant" if p_value < alpha else "Not significant"


def significance_stars(p_value: float) -> str:
    if pd.isna(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    if p_value < 0.10:
        return "†"
    return ""


# =====================================================
# PANEL REGRESSION: DATA AND MODELS
# =====================================================

def prepare_model_data(
    df: pd.DataFrame,
    entity_col: str,
    time_col: str,
    dependent_col: str,
    independent_cols: List[str],
) -> pd.DataFrame:
    working = df[[entity_col, time_col, dependent_col] + independent_cols].copy()
    working["__source_row__"] = working.index
    working["__entity__"] = working[entity_col].astype(str)
    working["__time__"] = working[time_col].astype(str)
    working["__y__"] = to_numeric_series(working[dependent_col])

    for col in independent_cols:
        working[col] = to_numeric_series(working[col])

    working = working.dropna(subset=["__entity__", "__time__", "__y__"] + independent_cols)
    working = working.reset_index(drop=True)
    return working


def get_y_x(data: pd.DataFrame, independent_cols: List[str]) -> Tuple[pd.Series, pd.DataFrame]:
    y = pd.to_numeric(data["__y__"], errors="coerce")
    X = data[independent_cols].apply(pd.to_numeric, errors="coerce")
    X = sm.add_constant(X, has_constant="add")
    return y, X


def fit_pooled_ols(data: pd.DataFrame, independent_cols: List[str]):
    y, X = get_y_x(data, independent_cols)
    model = sm.OLS(y, X).fit()
    return model, y, X


def build_fe_design(
    data: pd.DataFrame,
    independent_cols: List[str],
    fixed_effect_type: str,
):
    y = pd.to_numeric(data["__y__"], errors="coerce")
    X_parts = [data[independent_cols].apply(pd.to_numeric, errors="coerce")]
    dummy_columns = []

    if fixed_effect_type in ["Entity fixed effects", "Entity and time fixed effects"]:
        entity_dummies = pd.get_dummies(data["__entity__"], prefix="Entity", drop_first=True, dtype=float)
        dummy_columns.extend(entity_dummies.columns.tolist())
        X_parts.append(entity_dummies)

    if fixed_effect_type in ["Time fixed effects", "Entity and time fixed effects"]:
        time_dummies = pd.get_dummies(data["__time__"], prefix="Time", drop_first=True, dtype=float)
        dummy_columns.extend(time_dummies.columns.tolist())
        X_parts.append(time_dummies)

    X = pd.concat(X_parts, axis=1)
    X = sm.add_constant(X, has_constant="add")
    model = sm.OLS(y, X).fit()
    return model, X, dummy_columns


def fit_random_effects_fgls(data: pd.DataFrame, independent_cols: List[str]):
    """
    Entity random-intercept Feasible GLS using a quasi-demeaning transformation.
    This is a practical REM implementation based on estimated variance components.
    """
    pooled_model, pooled_y, pooled_X = fit_pooled_ols(data, independent_cols)

    # Entity FE helps estimate idiosyncratic variance.
    fe_model_entity, _, _ = build_fe_design(data, independent_cols, "Entity fixed effects")

    n_obs = len(data)
    n_entities = data["__entity__"].nunique()
    k = len(independent_cols) + 1

    sigma_e2 = float(np.sum(np.asarray(fe_model_entity.resid, dtype=float) ** 2) / max(float(fe_model_entity.df_resid), 1.0))

    means = data.groupby("__entity__")[["__y__"] + independent_cols].mean(numeric_only=True)
    if len(means) > k:
        y_between = means["__y__"]
        X_between = sm.add_constant(means[independent_cols], has_constant="add")
        between_model = sm.OLS(y_between, X_between).fit()

        t_counts = data.groupby("__entity__").size().astype(float)
        t_bar = float(t_counts.mean()) if len(t_counts) else 1.0

        sigma_between_resid = float(np.sum(np.asarray(between_model.resid, dtype=float) ** 2) / max((len(means) - k), 1))
        sigma_u2 = max(0.0, sigma_between_resid - sigma_e2 / max(t_bar, 1.0))
    else:
        sigma_u2 = 0.0
        t_bar = float(data.groupby("__entity__").size().mean()) if n_entities > 0 else np.nan

    entity_means_y = data.groupby("__entity__")["__y__"].transform("mean")
    entity_means_x = data.groupby("__entity__")[independent_cols].transform("mean")
    t_i = data.groupby("__entity__")["__y__"].transform("size").astype(float)

    theta = 1.0 - np.sqrt(sigma_e2 / np.maximum(sigma_e2 + t_i * sigma_u2, 1e-12))
    if sigma_u2 <= 1e-12:
        theta = pd.Series(np.zeros(len(data)), index=data.index)

    y_re = data["__y__"] - theta * entity_means_y
    X_re = pd.DataFrame(index=data.index)
    X_re["const"] = 1.0 - theta
    for col in independent_cols:
        X_re[col] = data[col] - theta * entity_means_x[col]

    re_model = sm.OLS(y_re, X_re).fit()

    re_info = {
        "N Observations": n_obs,
        "N Entities": n_entities,
        "Average T": t_bar,
        "Sigma_e2": sigma_e2,
        "Sigma_u2": sigma_u2,
        "Theta Mean": float(np.mean(theta)),
        "Theta Min": float(np.min(theta)),
        "Theta Max": float(np.max(theta)),
    }

    return re_model, y_re, X_re, re_info


# =====================================================
# COVARIANCE ESTIMATORS AND OUTPUT TABLES
# =====================================================

def covariance_to_dataframe(cov, names: List[str]) -> pd.DataFrame:
    arr = np.asarray(cov, dtype=float)
    return pd.DataFrame(arr, index=names, columns=names)


def get_covariance_matrix(
    model,
    X: pd.DataFrame,
    residuals: np.ndarray,
    model_data: pd.DataFrame,
    covariance_type: str,
    dk_lags: int,
) -> pd.DataFrame:
    names = list(X.columns)

    if covariance_type == "Classical FGLS":
        return covariance_to_dataframe(model.cov_params(), names)

    if covariance_type == "HC1 robust":
        robust_res = model.get_robustcov_results(cov_type="HC1")
        return covariance_to_dataframe(robust_res.cov_params(), names)

    if covariance_type == "Cluster robust by entity":
        robust_res = model.get_robustcov_results(
            cov_type="cluster",
            groups=model_data["__entity__"].astype(str).values,
            use_correction=True,
        )
        return covariance_to_dataframe(robust_res.cov_params(), names)

    if covariance_type == "Driscoll-Kraay":
        return driscoll_kraay_covariance(X, residuals, model_data["__time__"], dk_lags)

    return covariance_to_dataframe(model.cov_params(), names)


def driscoll_kraay_covariance(
    X: pd.DataFrame,
    residuals: np.ndarray,
    time_values: pd.Series,
    lags: int,
) -> pd.DataFrame:
    """
    Driscoll-Kraay style covariance estimator based on cross-sectional sums of X_i,t * e_i,t.
    This implementation is intended as an applied diagnostic correction for panel regression output.
    """
    X_values = np.asarray(X, dtype=float)
    e = np.asarray(residuals, dtype=float).reshape(-1, 1)
    xe = X_values * e

    work = pd.DataFrame(xe, columns=list(X.columns))
    work["__time__"] = time_values.astype(str).values

    g = work.groupby("__time__")[list(X.columns)].sum()
    g = g.sort_index()
    G = g.to_numpy(dtype=float)
    T = G.shape[0]
    k = G.shape[1]

    if T <= 1:
        return covariance_to_dataframe(np.full((k, k), np.nan), list(X.columns))

    lags = int(max(0, min(lags, T - 1)))
    S = G.T @ G

    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        Gamma = G[lag:].T @ G[:-lag]
        S += weight * (Gamma + Gamma.T)

    XTX_inv = np.linalg.pinv(X_values.T @ X_values)
    n = X_values.shape[0]
    df_correction = n / max(n - k, 1)
    cov = df_correction * (XTX_inv @ S @ XTX_inv)
    return covariance_to_dataframe(cov, list(X.columns))


def coefficient_table_from_cov(
    model,
    cov: pd.DataFrame,
    model_name: str,
    covariance_type: str,
    alpha: float,
    variables_to_show: Optional[List[str]] = None,
) -> pd.DataFrame:
    rows = []
    params = pd.Series(model.params)
    df_resid = float(getattr(model, "df_resid", max(len(params) - 1, 1)))
    conf_multiplier = stats.t.ppf(1 - alpha / 2, df_resid) if df_resid > 0 else 1.96

    for param_name in params.index:
        if variables_to_show is not None and param_name not in variables_to_show:
            continue

        beta = float(params[param_name])
        variance = float(cov.loc[param_name, param_name]) if param_name in cov.index and param_name in cov.columns else np.nan
        se = math.sqrt(variance) if np.isfinite(variance) and variance >= 0 else np.nan
        t_stat = beta / se if pd.notna(se) and se != 0 else np.nan
        p_value = 2 * stats.t.sf(abs(t_stat), df_resid) if pd.notna(t_stat) and df_resid > 0 else np.nan

        rows.append({
            "Model": model_name,
            "Covariance": covariance_type,
            "Variable": param_name,
            "Coefficient": beta,
            "Std. Error": se,
            "t-statistic": t_stat,
            "p-value": p_value,
            "Significance": significance_stars(p_value),
            "Decision": significance_decision(p_value, alpha),
            "CI Lower": beta - conf_multiplier * se if pd.notna(se) else np.nan,
            "CI Upper": beta + conf_multiplier * se if pd.notna(se) else np.nan,
        })

    return pd.DataFrame(rows)


def rem_coefficient_tables(
    rem_model,
    rem_X: pd.DataFrame,
    rem_residuals: np.ndarray,
    model_data: pd.DataFrame,
    alpha: float,
    dk_lags: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cov_types = ["Classical FGLS", "HC1 robust", "Cluster robust by entity", "Driscoll-Kraay"]
    tables = []
    se_rows = []

    for cov_type in cov_types:
        cov = get_covariance_matrix(rem_model, rem_X, rem_residuals, model_data, cov_type, dk_lags)
        table = coefficient_table_from_cov(rem_model, cov, "REM/FGLS", cov_type, alpha, list(rem_X.columns))
        tables.append(table)

        for _, row in table.iterrows():
            se_rows.append({
                "Variable": row["Variable"],
                "Covariance": cov_type,
                "Coefficient": row["Coefficient"],
                "Std. Error": row["Std. Error"],
                "t-statistic": row["t-statistic"],
                "p-value": row["p-value"],
            })

    combined = pd.concat(tables, ignore_index=True)
    se_comparison = pd.DataFrame(se_rows)
    return combined, se_comparison


def model_fit_table(models: Dict[str, object]) -> pd.DataFrame:
    rows = []
    for model_name, model in models.items():
        rows.append({
            "Model": model_name,
            "N": int(model.nobs),
            "R-Squared": float(getattr(model, "rsquared", np.nan)),
            "Adjusted R-Squared": float(getattr(model, "rsquared_adj", np.nan)),
            "F-statistic": float(getattr(model, "fvalue", np.nan)) if getattr(model, "fvalue", None) is not None else np.nan,
            "Prob(F-statistic)": float(getattr(model, "f_pvalue", np.nan)) if getattr(model, "f_pvalue", None) is not None else np.nan,
            "AIC": float(getattr(model, "aic", np.nan)),
            "BIC": float(getattr(model, "bic", np.nan)),
            "Residual Std. Error": math.sqrt(float(np.sum(np.asarray(model.resid, dtype=float) ** 2)) / max(float(model.df_resid), 1.0)),
            "DF Residual": float(getattr(model, "df_resid", np.nan)),
        })
    return pd.DataFrame(rows)


# =====================================================
# MODEL SELECTION TESTS
# =====================================================

def hausman_test(fem_model, rem_model, independent_cols: List[str], alpha: float) -> pd.DataFrame:
    common_vars = [col for col in independent_cols if col in fem_model.params.index and col in rem_model.params.index]

    if not common_vars:
        stat = np.nan
        p_value = np.nan
        df = 0
    else:
        b_fe = fem_model.params[common_vars].to_numpy(dtype=float)
        b_re = rem_model.params[common_vars].to_numpy(dtype=float)
        v_fe = fem_model.cov_params().loc[common_vars, common_vars].to_numpy(dtype=float)
        v_re = rem_model.cov_params().loc[common_vars, common_vars].to_numpy(dtype=float)
        diff = b_fe - b_re
        v_diff = v_fe - v_re

        try:
            stat = float(diff.T @ np.linalg.pinv(v_diff) @ diff)
            if stat < 0:
                stat = abs(stat)
        except Exception:
            stat = np.nan

        df = len(common_vars)
        p_value = stats.chi2.sf(stat, df) if np.isfinite(stat) and df > 0 else np.nan

    return pd.DataFrame([{
        "Test": "Hausman test (REM vs FEM)",
        "Null Hypothesis": "REM is consistent and efficient; entity effects are not correlated with regressors",
        "Alternative Hypothesis": "FEM is preferred; entity effects may be correlated with regressors",
        "Statistic": stat,
        "df": df,
        "p-value": p_value,
        "Decision": significance_decision(p_value, alpha),
        "Preferred Model": "FEM" if pd.notna(p_value) and p_value < alpha else "REM",
    }])


def breusch_pagan_lm_panel_test(data: pd.DataFrame, pooled_model, alpha: float) -> pd.DataFrame:
    residual_df = pd.DataFrame({"Entity": data["__entity__"], "Residual": pooled_model.resid})
    n_entities = residual_df["Entity"].nunique()
    t_bar = residual_df.groupby("Entity").size().mean()
    sse = float(np.sum(residual_df["Residual"] ** 2))
    sum_entity_resid_sq = float(np.sum(residual_df.groupby("Entity")["Residual"].sum() ** 2))

    if n_entities <= 1 or t_bar <= 1 or sse <= 0:
        lm_stat = np.nan
        p_value = np.nan
    else:
        component = (sum_entity_resid_sq / sse) - 1.0
        lm_stat = float((n_entities * t_bar / (2.0 * (t_bar - 1.0))) * (component ** 2))
        p_value = stats.chi2.sf(lm_stat, 1)

    return pd.DataFrame([{
        "Test": "Breusch-Pagan LM test (CEM vs REM)",
        "Null Hypothesis": "No random effects; CEM is adequate",
        "Alternative Hypothesis": "Random effects exist; REM is preferred",
        "Statistic": lm_stat,
        "df": 1,
        "p-value": p_value,
        "Decision": significance_decision(p_value, alpha),
        "Preferred Model": "REM" if pd.notna(p_value) and p_value < alpha else "CEM",
    }])


# =====================================================
# DIAGNOSTIC TESTS
# =====================================================

def multicollinearity_tables(model_data: pd.DataFrame, independent_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    X = model_data[independent_cols].apply(pd.to_numeric, errors="coerce").dropna()
    X_const = sm.add_constant(X, has_constant="add")

    rows = []
    for i, col in enumerate(X_const.columns):
        if col == "const":
            continue
        try:
            vif = float(variance_inflation_factor(X_const.values, i))
        except Exception:
            vif = np.nan

        rows.append({
            "Variable": col,
            "VIF": vif,
            "Tolerance": (1 / vif) if pd.notna(vif) and vif != 0 else np.nan,
            "Common Rule": "Potential multicollinearity" if pd.notna(vif) and vif > 10 else "Acceptable",
        })

    vif_table = pd.DataFrame(rows)
    corr_matrix = X.corr()
    return vif_table, corr_matrix


def heteroskedasticity_tests(residuals: np.ndarray, X: pd.DataFrame, alpha: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []

    try:
        bp_lm, bp_lm_p, bp_f, bp_f_p = het_breuschpagan(residuals, X)
        rows.append({
            "Test": "Breusch-Pagan heteroskedasticity test",
            "LM Statistic": bp_lm,
            "LM p-value": bp_lm_p,
            "F Statistic": bp_f,
            "F p-value": bp_f_p,
            "Decision": "Heteroskedasticity detected" if bp_lm_p < alpha else "No heteroskedasticity detected",
        })
    except Exception as exc:
        rows.append({
            "Test": "Breusch-Pagan heteroskedasticity test",
            "LM Statistic": np.nan,
            "LM p-value": np.nan,
            "F Statistic": np.nan,
            "F p-value": np.nan,
            "Decision": str(exc),
        })

    try:
        white_lm, white_lm_p, white_f, white_f_p = het_white(residuals, X)
        rows.append({
            "Test": "White heteroskedasticity test",
            "LM Statistic": white_lm,
            "LM p-value": white_lm_p,
            "F Statistic": white_f,
            "F p-value": white_f_p,
            "Decision": "Heteroskedasticity detected" if white_lm_p < alpha else "No heteroskedasticity detected",
        })
    except Exception as exc:
        rows.append({
            "Test": "White heteroskedasticity test",
            "LM Statistic": np.nan,
            "LM p-value": np.nan,
            "F Statistic": np.nan,
            "F p-value": np.nan,
            "Decision": str(exc),
        })

    glejser_coef, glejser_summary = glejser_test(residuals, X, alpha)
    summary = pd.concat(
        [pd.DataFrame(rows), glejser_summary.rename(columns={"Statistic": "LM Statistic", "p-value": "LM p-value"})],
        ignore_index=True,
    )
    return summary, glejser_coef


def glejser_test(residuals: np.ndarray, X: pd.DataFrame, alpha: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    abs_resid = np.abs(np.asarray(residuals, dtype=float))

    try:
        model = sm.OLS(abs_resid, X).fit()
    except Exception:
        empty = pd.DataFrame(columns=["Variable", "Coefficient", "t-statistic", "p-value", "Decision"])
        summary = pd.DataFrame([{
            "Test": "Glejser Test",
            "Statistic": np.nan,
            "p-value": np.nan,
            "Decision": "Not available",
        }])
        return empty, summary

    rows = []
    for param_name in model.params.index:
        p_value = float(model.pvalues[param_name])
        rows.append({
            "Variable": param_name,
            "Coefficient": float(model.params[param_name]),
            "t-statistic": float(model.tvalues[param_name]),
            "p-value": p_value,
            "Decision": significance_decision(p_value, alpha),
        })

    summary = pd.DataFrame([{
        "Test": "Glejser Test",
        "Statistic": float(model.fvalue) if model.fvalue is not None else np.nan,
        "p-value": float(model.f_pvalue) if model.f_pvalue is not None else np.nan,
        "Decision": "Heteroskedasticity detected" if model.f_pvalue is not None and model.f_pvalue < alpha else "No heteroskedasticity detected",
    }])
    return pd.DataFrame(rows), summary


def runs_test(residuals: np.ndarray, alpha: float) -> pd.DataFrame:
    residuals = np.asarray(residuals, dtype=float)
    residuals = residuals[np.isfinite(residuals)]

    if len(residuals) < 3:
        return pd.DataFrame([{
            "Test": "Runs Test",
            "Statistic": np.nan,
            "p-value": np.nan,
            "Decision": "Not available",
        }])

    median = np.median(residuals)
    signs = residuals > median
    signs = signs[residuals != median]
    n1 = int(np.sum(signs))
    n2 = int(len(signs) - n1)

    if n1 == 0 or n2 == 0 or len(signs) < 2:
        runs = np.nan
        z_stat = np.nan
        p_value = np.nan
    else:
        runs = 1 + int(np.sum(signs[1:] != signs[:-1]))
        expected_runs = 1 + (2 * n1 * n2) / (n1 + n2)
        variance_runs = (2 * n1 * n2 * (2 * n1 * n2 - n1 - n2)) / (((n1 + n2) ** 2) * (n1 + n2 - 1))
        z_stat = (runs - expected_runs) / math.sqrt(variance_runs) if variance_runs > 0 else np.nan
        p_value = 2 * stats.norm.sf(abs(z_stat)) if np.isfinite(z_stat) else np.nan

    return pd.DataFrame([{
        "Test": "Runs Test",
        "Statistic": z_stat,
        "Runs": runs,
        "p-value": p_value,
        "Decision": "No residual pattern detected" if pd.notna(p_value) and p_value >= alpha else "Residual pattern detected",
    }])


def panel_ar1_residual_test(model_data: pd.DataFrame, residuals: np.ndarray, alpha: float) -> pd.DataFrame:
    work = pd.DataFrame({
        "Entity": model_data["__entity__"].astype(str).values,
        "Time": model_data["__time__"].astype(str).values,
        "Residual": np.asarray(residuals, dtype=float),
    }).copy()

    # Sort by entity and time as strings. The test is a practical diagnostic, so time values should be ordered in data input.
    work = work.sort_values(["Entity", "Time"]).reset_index(drop=True)
    work["LagResidual"] = work.groupby("Entity")["Residual"].shift(1)
    ar_data = work.dropna(subset=["Residual", "LagResidual"])

    if len(ar_data) < 5:
        return pd.DataFrame([{
            "Test": "Panel residual AR(1) diagnostic",
            "Statistic": np.nan,
            "p-value": np.nan,
            "Decision": "Not enough lagged residuals",
            "Note": "Requires at least two time periods within entities.",
        }])

    y = ar_data["Residual"].astype(float)
    X = sm.add_constant(ar_data["LagResidual"].astype(float), has_constant="add")
    ar_model = sm.OLS(y, X).fit()
    rho = float(ar_model.params["LagResidual"])
    t_stat = float(ar_model.tvalues["LagResidual"])
    p_value = float(ar_model.pvalues["LagResidual"])

    return pd.DataFrame([{
        "Test": "Panel residual AR(1) diagnostic",
        "Statistic": t_stat,
        "p-value": p_value,
        "Decision": "Autocorrelation detected" if p_value < alpha else "No autocorrelation detected",
        "Note": f"Estimated AR(1) residual coefficient = {rho:.4f}. This is a practical diagnostic, not a full Wooldridge implementation.",
    }])


def autocorrelation_tests(model_data: pd.DataFrame, residuals: np.ndarray, alpha: float) -> pd.DataFrame:
    runs_df = runs_test(residuals, alpha)
    dw_value = durbin_watson(residuals)

    dw_df = pd.DataFrame([{
        "Test": "Durbin-Watson",
        "Statistic": float(dw_value),
        "Runs": np.nan,
        "p-value": np.nan,
        "Decision": "Approximately no autocorrelation if close to 2; near 0 indicates positive autocorrelation; near 4 indicates negative autocorrelation.",
    }])

    ar1_df = panel_ar1_residual_test(model_data, residuals, alpha)
    return pd.concat([runs_df, dw_df, ar1_df], ignore_index=True)


def normality_tests(residuals: np.ndarray, alpha: float) -> pd.DataFrame:
    residuals = np.asarray(residuals, dtype=float)
    residuals = residuals[np.isfinite(residuals)]
    rows = []
    n = len(residuals)

    if n < 3:
        return pd.DataFrame(columns=["Test", "Statistic", "p-value", "Decision", "Note"])

    z = (residuals - np.mean(residuals)) / np.std(residuals, ddof=1)

    for method_label, method in [("Kolmogorov-Smirnov Exact", "exact"), ("Kolmogorov-Smirnov Asymptotic", "asymp")]:
        try:
            stat, p = stats.kstest(z, "norm", method=method)
            rows.append({
                "Test": method_label,
                "Statistic": stat,
                "p-value": p,
                "Decision": "Normal residuals" if p >= alpha else "Non-normal residuals",
                "Note": "Based on standardized residuals.",
            })
        except Exception as exc:
            rows.append({"Test": method_label, "Statistic": np.nan, "p-value": np.nan, "Decision": "Not available", "Note": str(exc)})

    try:
        jb = stats.jarque_bera(residuals)
        rows.append({
            "Test": "Jarque-Bera",
            "Statistic": float(jb.statistic),
            "p-value": float(jb.pvalue),
            "Decision": "Normal residuals" if jb.pvalue >= alpha else "Non-normal residuals",
            "Note": "Skewness-kurtosis normality test.",
        })
    except Exception as exc:
        rows.append({"Test": "Jarque-Bera", "Statistic": np.nan, "p-value": np.nan, "Decision": "Not available", "Note": str(exc)})

    try:
        sample = residuals if n <= 5000 else residuals[:5000]
        shapiro_stat, shapiro_p = stats.shapiro(sample)
        rows.append({
            "Test": "Shapiro-Wilk",
            "Statistic": float(shapiro_stat),
            "p-value": float(shapiro_p),
            "Decision": "Normal residuals" if shapiro_p >= alpha else "Non-normal residuals",
            "Note": "" if n <= 5000 else "Computed on first 5000 residuals.",
        })
    except Exception as exc:
        rows.append({"Test": "Shapiro-Wilk", "Statistic": np.nan, "p-value": np.nan, "Decision": "Not available", "Note": str(exc)})

    try:
        ad = stats.anderson(residuals, dist="norm")
        levels = list(ad.significance_level)
        cv_5 = ad.critical_values[levels.index(5.0)] if 5.0 in levels else np.nan
        rows.append({
            "Test": "Anderson-Darling",
            "Statistic": float(ad.statistic),
            "p-value": np.nan,
            "Decision": "Normal residuals" if np.isfinite(cv_5) and ad.statistic < cv_5 else "Non-normal residuals",
            "Note": f"Critical value at 5% = {cv_5}. SciPy Anderson-Darling does not return a direct p-value.",
        })
    except Exception as exc:
        rows.append({"Test": "Anderson-Darling", "Statistic": np.nan, "p-value": np.nan, "Decision": "Not available", "Note": str(exc)})

    return pd.DataFrame(rows)


def outlier_influence_table(model, X: pd.DataFrame, base_data: pd.DataFrame) -> pd.DataFrame:
    try:
        influence = OLSInfluence(model)
        studentized = influence.resid_studentized_external
        leverage = influence.hat_matrix_diag
        cooks = influence.cooks_distance[0]
    except Exception:
        residuals = np.asarray(model.resid, dtype=float)
        studentized = (residuals - np.mean(residuals)) / np.std(residuals, ddof=1)
        leverage = np.repeat(np.nan, len(residuals))
        cooks = np.repeat(np.nan, len(residuals))

    n = len(base_data)
    p = X.shape[1]
    leverage_cutoff = 2 * p / max(n, 1)
    cooks_cutoff = 4 / max(n, 1)

    result = pd.DataFrame({
        "Source Row": base_data["__source_row__"].values,
        "Entity": base_data["__entity__"].astype(str).values,
        "Time": base_data["__time__"].astype(str).values,
        "Residual": np.asarray(model.resid, dtype=float),
        "Studentized Residual": np.asarray(studentized, dtype=float),
        "Leverage": np.asarray(leverage, dtype=float),
        "Cook's Distance": np.asarray(cooks, dtype=float),
    })

    result["Residual Outlier"] = np.abs(result["Studentized Residual"]) > 3
    result["High Leverage"] = result["Leverage"] > leverage_cutoff
    result["Influential by Cook"] = result["Cook's Distance"] > cooks_cutoff
    result["Any Flag"] = result[["Residual Outlier", "High Leverage", "Influential by Cook"]].any(axis=1)
    result["Rule"] = f"|Studentized residual| > 3; leverage > {leverage_cutoff:.4f}; Cook's D > {cooks_cutoff:.4f}"
    return result


# =====================================================
# FIGURES AND EXCEL EXPORT
# =====================================================

def fig_to_png_bytes(fig, dpi: int, transparent_background: bool = False) -> bytes:
    buffer = BytesIO()
    fig.savefig(
        buffer,
        format="png",
        dpi=dpi,
        bbox_inches="tight",
        facecolor="none" if transparent_background else fig.get_facecolor(),
        transparent=transparent_background,
    )
    buffer.seek(0)
    return buffer.getvalue()


def residual_boxplot_figure(residuals: np.ndarray, theme_name: str, title: str, width: float, height: float) -> plt.Figure:
    theme = THEMES.get(theme_name, THEMES["White Publication"])
    fig, ax = plt.subplots(figsize=(width, height))
    fig.patch.set_facecolor(theme["figure_facecolor"])
    ax.set_facecolor(theme["axes_facecolor"])

    box = ax.boxplot(
        residuals,
        vert=True,
        patch_artist=True,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": theme["accent_color"], "markeredgecolor": "white", "markersize": 7},
        medianprops={"color": "white", "linewidth": 1.4},
    )

    for patch in box["boxes"]:
        patch.set_facecolor(theme["main_color"])
        patch.set_alpha(0.85)

    ax.set_title(title, fontsize=16, fontweight="bold", color=theme["text_color"])
    ax.set_ylabel("Residual", fontsize=12, color=theme["text_color"])
    ax.tick_params(colors=theme["text_color"])
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.45, color=theme["grid_color"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color(theme["spine_color"])
    ax.spines["left"].set_color(theme["spine_color"])
    fig.tight_layout()
    return fig


def residual_fitted_figure(fitted: np.ndarray, residuals: np.ndarray, theme_name: str, title: str, width: float, height: float) -> plt.Figure:
    theme = THEMES.get(theme_name, THEMES["White Publication"])
    fig, ax = plt.subplots(figsize=(width, height))
    fig.patch.set_facecolor(theme["figure_facecolor"])
    ax.set_facecolor(theme["axes_facecolor"])

    ax.scatter(fitted, residuals, s=45, alpha=0.75, color=theme["main_color"], edgecolor="white", linewidth=0.6)
    ax.axhline(0, color=theme["accent_color"], linewidth=1.4, linestyle="--")
    ax.set_title(title, fontsize=16, fontweight="bold", color=theme["text_color"])
    ax.set_xlabel("Fitted value", fontsize=12, color=theme["text_color"])
    ax.set_ylabel("Residual", fontsize=12, color=theme["text_color"])
    ax.tick_params(colors=theme["text_color"])
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45, color=theme["grid_color"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color(theme["spine_color"])
    ax.spines["left"].set_color(theme["spine_color"])
    fig.tight_layout()
    return fig


def style_excel_workbook(workbook) -> None:
    header_fill = PatternFill(start_color=BRAND_COLOR, end_color=BRAND_COLOR, fill_type="solid")
    white_font = Font(color="FFFFFF", bold=True)
    thin_border = Border(
        left=Side(style="thin", color="D9E2F3"),
        right=Side(style="thin", color="D9E2F3"),
        top=Side(style="thin", color="D9E2F3"),
        bottom=Side(style="thin", color="D9E2F3"),
    )

    for sheet_name in workbook.sheetnames:
        ws = workbook[sheet_name]
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions

        for cell in ws[1]:
            cell.font = white_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = thin_border

        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(vertical="top", wrap_text=True)
                cell.border = thin_border

        for col_idx in range(1, ws.max_column + 1):
            col_letter = get_column_letter(col_idx)
            max_length = 0
            for cell in ws[col_letter]:
                if cell.value is not None:
                    max_length = max(max_length, len(str(cell.value)))
            ws.column_dimensions[col_letter].width = min(max(max_length + 2, 12), 60)


def dataframe_to_excel_bytes(sheets: Dict[str, pd.DataFrame]) -> bytes:
    output = BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        used_names = set()
        for sheet_name, df in sheets.items():
            safe_sheet = re.sub(r"[^A-Za-z0-9 _-]", "", str(sheet_name)).strip()[:31]
            if not safe_sheet:
                safe_sheet = "Sheet"
            base_name = safe_sheet
            i = 1
            while safe_sheet in used_names:
                suffix = f"_{i}"
                safe_sheet = f"{base_name[:31-len(suffix)]}{suffix}"
                i += 1
            used_names.add(safe_sheet)
            df.to_excel(writer, sheet_name=safe_sheet, index=False)

        style_excel_workbook(writer.book)

    output.seek(0)
    return output.getvalue()


# =====================================================
# HEADER
# =====================================================

with st.container():
    left, right = st.columns([1, 4])
    with left:
        if LOGO_PATH.exists():
            safe_streamlit_image(LOGO_PATH, width=220)
        else:
            st.markdown("### STATCAL")
    with right:
        st.title(APP_NAME)
        st.subheader(APP_TITLE)
        st.caption(
            "A Python Streamlit application for Random Effect Model estimation using random-effects GLS/FGLS, "
            "supported by model selection tests and regression diagnostics."
        )

st.markdown(
    f"""
    **Website:** [{WEBSITE_URL}]({WEBSITE_URL})  
    **STATCAL ONLINE Page:** [{STATCAL_ONLINE_URL}]({STATCAL_ONLINE_URL})  
    **Training Data / Sample Data:** [Open Google Drive Folder]({TRAINING_DATA_URL})  
    **{APP_UPDATED}**  

    **Purpose:** Upload panel data, choose cross-section and time variables, estimate a Random Effect Model using
    feasible GLS, evaluate REM using Hausman Test and Breusch-Pagan LM Test, inspect VIF, heteroskedasticity,
    autocorrelation, robust standard errors, cluster robust standard errors, and Driscoll-Kraay standard errors.

    ---
    """
)


# =====================================================
# DATA INPUT
# =====================================================

st.sidebar.header("1. Data Input")
st.sidebar.markdown(f"**Training Data / Sample Data:** [Open Google Drive Folder]({TRAINING_DATA_URL})")
st.sidebar.caption("Download the sample Excel dataset from Google Drive, then upload it using the menu below.")

uploaded_file = st.sidebar.file_uploader("Upload Excel file", type=["xlsx", "xls"], help="Upload panel data in Excel format.")

use_sample_data = False
if uploaded_file is None and SAMPLE_DATA_PATH.exists():
    use_sample_data = st.sidebar.checkbox("Use sample data: data keuangan.xlsx", value=True)

try:
    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        source_name = uploaded_file.name
    elif use_sample_data:
        file_bytes = SAMPLE_DATA_PATH.read_bytes()
        source_name = SAMPLE_DATA_PATH.name
    else:
        st.info("Please upload an Excel file to start the analysis.")
        st.stop()

    sheet_names = read_excel_sheets(file_bytes)
    sheet_name = st.sidebar.selectbox("Worksheet", sheet_names, index=0)
    df = read_excel_file(file_bytes, sheet_name)

except Exception as exc:
    st.error("Failed to read the Excel file.")
    st.exception(exc)
    st.stop()

if df.empty:
    st.error("The selected worksheet is empty.")
    st.stop()

columns = df.columns.tolist()
numeric_candidates = detect_numeric_columns(df)

if len(numeric_candidates) < 2:
    st.error("At least two numeric variables are required for Random Effect Model estimation.")
    st.stop()


# =====================================================
# PANEL STRUCTURE AND FILTERS
# =====================================================

st.sidebar.header("2. Panel Structure and Filters")

entity_col = st.sidebar.selectbox(
    "Cross-section / entity variable",
    options=columns,
    index=default_cross_section_column(columns),
)

time_col = st.sidebar.selectbox(
    "Time / period variable",
    options=columns,
    index=default_time_column(columns),
)

entity_values = sorted_unique_values(df[entity_col])
selected_entities = st.sidebar.multiselect(
    f"Select {entity_col} values",
    options=entity_values,
    default=entity_values,
    format_func=lambda x: str(x),
)

time_values = sorted_unique_values(df[time_col])
selected_times = st.sidebar.multiselect(
    f"Select {time_col} values",
    options=time_values,
    default=time_values,
    format_func=lambda x: str(x),
)

filtered_df = df[df[entity_col].isin(selected_entities) & df[time_col].isin(selected_times)].copy()

if filtered_df.empty:
    st.error("No rows remain after entity/time filtering. Please adjust the filters.")
    st.stop()

manual_row_selection = st.sidebar.checkbox("Enable manual row selection", value=False)
if manual_row_selection:
    st.sidebar.caption("Use the checkbox table below to include or exclude specific rows after entity/time filtering.")
    selection_df = filtered_df.reset_index().rename(columns={"index": "Source Row"})
    selection_df.insert(0, "Use", True)

    if len(selection_df) <= 1000:
        edited_selection = st.sidebar.data_editor(
            selection_df[["Use", "Source Row", entity_col, time_col]].head(1000),
            hide_index=True,
            num_rows="fixed",
            height=320,
        )
        selected_source_rows = edited_selection.loc[edited_selection["Use"], "Source Row"].tolist()
        filtered_df = filtered_df.loc[selected_source_rows].copy()
    else:
        source_rows = selection_df["Source Row"].tolist()
        selected_source_rows = st.sidebar.multiselect(
            "Select source rows to include",
            options=source_rows,
            default=source_rows[: min(200, len(source_rows))],
        )
        filtered_df = filtered_df.loc[selected_source_rows].copy()

if filtered_df.empty:
    st.error("No rows remain after manual row selection.")
    st.stop()


# =====================================================
# MODEL VARIABLES AND SETTINGS
# =====================================================

st.sidebar.header("3. REM/GLS Model Variables")

dependent_col = st.sidebar.selectbox(
    "Dependent variable",
    options=numeric_candidates,
    index=default_dependent_column(numeric_candidates),
)

independent_options = [col for col in numeric_candidates if col != dependent_col]
independent_cols = st.sidebar.multiselect(
    "Independent variables",
    options=independent_options,
    default=default_independent_columns(independent_options, dependent_col),
)

if not independent_cols:
    st.warning("Please select at least one independent variable.")
    st.stop()

fixed_effect_type = st.sidebar.selectbox(
    "Fixed effect structure for Hausman comparison",
    ["Entity fixed effects", "Time fixed effects", "Entity and time fixed effects"],
    index=0,
)

alpha = st.sidebar.selectbox("Significance level (alpha)", [0.10, 0.05, 0.01], index=1)
decimal_digits = st.sidebar.slider("Decimal digits", min_value=0, max_value=8, value=4, step=1)

st.sidebar.header("4. Standard Error Settings")
main_covariance_type = st.sidebar.selectbox(
    "Main REM covariance table",
    ["Classical FGLS", "HC1 robust", "Cluster robust by entity", "Driscoll-Kraay"],
    index=2,
)

# Automatic default for Driscoll-Kraay lags based on number of periods is computed later.
temporary_period_count = max(1, len(time_values))
default_dk_lag = int(max(1, math.floor(4 * ((temporary_period_count / 100) ** (2 / 9))))) if temporary_period_count > 1 else 0
dk_lags = st.sidebar.slider("Driscoll-Kraay lag length", min_value=0, max_value=10, value=min(default_dk_lag, 10), step=1)

st.sidebar.header("5. Export and Plot Settings")
plot_theme = st.sidebar.selectbox("Residual plot background theme", list(THEMES.keys()), index=0)
figure_width = st.sidebar.slider("Figure width", 4.0, 16.0, 7.0, 0.5)
figure_height = st.sidebar.slider("Figure height", 3.0, 12.0, 5.0, 0.5)
dpi = st.sidebar.selectbox("PNG resolution / DPI", [300, 600, 900, 1200, 1500], index=1)
transparent_background = st.sidebar.checkbox("Transparent PNG background", value=False)


# =====================================================
# ESTIMATION
# =====================================================

model_data = cached_prepare_model_data(
    filtered_df,
    entity_col,
    time_col,
    dependent_col,
    tuple(independent_cols),
)

if len(model_data) <= len(independent_cols) + 2:
    st.error("Not enough valid observations after cleaning numeric variables. Please adjust variables or filters.")
    st.stop()

if model_data["__entity__"].nunique() < 2:
    st.error("At least two cross-section entities are required for Random Effect Model estimation.")
    st.stop()

if model_data["__time__"].nunique() < 2:
    st.warning("Only one time period was detected. Random effects panel diagnostics may be limited.")

try:
    cem_model, cem_y, cem_X, fem_model, fem_X, dummy_columns, rem_model, rem_y, rem_X, rem_info = cached_estimate_models(
        model_data,
        tuple(independent_cols),
        fixed_effect_type,
    )
except Exception as exc:
    st.error("Failed to estimate the Random Effect Model. Please check the selected variables and data.")
    st.exception(exc)
    st.stop()

rem_residuals = np.asarray(rem_model.resid, dtype=float)
selected_cov = get_covariance_matrix(rem_model, rem_X, rem_residuals, model_data, main_covariance_type, dk_lags)
rem_coef_main = coefficient_table_from_cov(
    rem_model,
    selected_cov,
    "REM/FGLS",
    main_covariance_type,
    alpha,
    list(rem_X.columns),
)

rem_coef_all, rem_se_comparison = rem_coefficient_tables(
    rem_model,
    rem_X,
    rem_residuals,
    model_data,
    alpha,
    dk_lags,
)

fit_all = model_fit_table({
    "CEM/Pooled OLS": cem_model,
    "FEM for Hausman comparison": fem_model,
    "REM/FGLS": rem_model,
})

hausman_df = hausman_test(fem_model, rem_model, independent_cols, alpha)
bp_lm_df = breusch_pagan_lm_panel_test(model_data, cem_model, alpha)
model_selection_tests = pd.concat([bp_lm_df, hausman_df], ignore_index=True)

vif_df, independent_corr = multicollinearity_tables(model_data, independent_cols)
hetero_summary_df, glejser_coef_df = heteroskedasticity_tests(rem_residuals, rem_X, alpha)
autocorr_df = autocorrelation_tests(model_data, rem_residuals, alpha)
normality_df = normality_tests(rem_residuals, alpha)
outlier_df = outlier_influence_table(rem_model, rem_X, model_data)
flagged_outliers_df = outlier_df[outlier_df["Any Flag"]].copy()


# =====================================================
# MAIN DISPLAY
# =====================================================

st.subheader("Dataset Preview")
st.write(f"**Source:** {source_name} | **Worksheet:** {sheet_name}")
st.dataframe(make_arrow_safe_dataframe(df.head(50)))

metric_1, metric_2, metric_3, metric_4 = st.columns(4)
with metric_1:
    st.metric("Original rows", f"{len(df):,}")
with metric_2:
    st.metric("Rows analyzed", f"{len(model_data):,}")
with metric_3:
    st.metric("Cross-sections", f"{model_data['__entity__'].nunique():,}")
with metric_4:
    st.metric("Periods", f"{model_data['__time__'].nunique():,}")

with st.expander("Filtered and cleaned model data preview", expanded=False):
    preview_cols = [entity_col, time_col, dependent_col] + independent_cols
    st.dataframe(make_arrow_safe_dataframe(model_data[preview_cols].head(200)))

st.subheader("Random Effects GLS / FGLS Results")
st.write(
    "The main model is estimated using an entity random-intercept Feasible GLS approach with quasi-demeaning. "
    "The coefficient table below uses the selected standard error method."
)

st.markdown(f"#### REM/FGLS Coefficients - {main_covariance_type}")
st.dataframe(format_numeric_df(rem_coef_main, decimal_digits))

st.markdown("#### REM Variance Components and Quasi-Demeaning Information")
rem_info_df = pd.DataFrame([rem_info])
st.dataframe(format_numeric_df(rem_info_df, decimal_digits))

with st.expander("All REM standard error methods", expanded=False):
    st.dataframe(format_numeric_df(rem_coef_all, decimal_digits))

with st.expander("Standard error comparison by covariance estimator", expanded=False):
    se_pivot = rem_se_comparison.pivot_table(
        index="Variable",
        columns="Covariance",
        values=["Std. Error", "p-value"],
        aggfunc="first",
    )
    st.dataframe(format_numeric_df(se_pivot.reset_index(), decimal_digits))

st.markdown("#### Model Fit Summary")
st.dataframe(format_numeric_df(fit_all, decimal_digits))

st.subheader("Model Selection Tests for REM")
st.write(
    "The Breusch-Pagan LM Test evaluates CEM versus REM. The Hausman Test evaluates REM versus FEM. "
    "A non-significant Hausman Test generally supports REM, while a significant Hausman Test indicates FEM may be more appropriate."
)
st.dataframe(format_numeric_df(model_selection_tests, decimal_digits))

st.subheader("Multicollinearity Diagnostics")
col_vif, col_corr = st.columns([1, 1])
with col_vif:
    st.markdown("#### VIF and Tolerance")
    st.dataframe(format_numeric_df(vif_df, decimal_digits))
with col_corr:
    st.markdown("#### Correlation Matrix among Independent Variables")
    st.dataframe(format_numeric_df(independent_corr.reset_index().rename(columns={"index": "Variable"}), decimal_digits))

st.subheader("Error Structure Diagnostics")
col_h, col_a = st.columns([1, 1])
with col_h:
    st.markdown("#### Heteroskedasticity Tests")
    st.dataframe(format_numeric_df(hetero_summary_df, decimal_digits))
    st.markdown("#### Glejser Test Coefficients")
    st.dataframe(format_numeric_df(glejser_coef_df, decimal_digits))

with col_a:
    st.markdown("#### Autocorrelation Diagnostics")
    st.dataframe(format_numeric_df(autocorr_df, decimal_digits))
    st.markdown("#### Normality Tests as Additional Diagnostics")
    st.dataframe(format_numeric_df(normality_df, decimal_digits))

st.info(
    "If heteroskedasticity or autocorrelation is detected, the REM/FGLS coefficients may still be interpreted carefully, "
    "but conventional standard errors can be unreliable. Consider HC1 robust, cluster-robust by entity, or Driscoll-Kraay standard errors."
)

st.subheader("Residual Outlier and Influence Diagnostics")
metric_o1, metric_o2, metric_o3 = st.columns(3)
with metric_o1:
    st.metric("Residual outliers", f"{int(outlier_df['Residual Outlier'].sum()):,}")
with metric_o2:
    st.metric("High leverage", f"{int(outlier_df['High Leverage'].sum()):,}")
with metric_o3:
    st.metric("Influential by Cook", f"{int(outlier_df['Influential by Cook'].sum()):,}")

if flagged_outliers_df.empty:
    st.success("No flagged observations were detected using the selected rules.")
else:
    st.markdown("#### Flagged Observations")
    st.dataframe(format_numeric_df(flagged_outliers_df, decimal_digits))

with st.expander("Full residual diagnostic table", expanded=False):
    st.dataframe(format_numeric_df(outlier_df, decimal_digits))


# =====================================================
# RESIDUAL VISUALIZATION
# =====================================================

st.subheader("Residual Diagnostic Plots")

plot_col1, plot_col2 = st.columns(2)
with plot_col1:
    resid_box_fig = residual_boxplot_figure(
        residuals=rem_residuals,
        theme_name=plot_theme,
        title="REM/FGLS Residual Boxplot",
        width=figure_width,
        height=figure_height,
    )
    st.pyplot(resid_box_fig)
    resid_box_png = fig_to_png_bytes(resid_box_fig, dpi=dpi, transparent_background=transparent_background)
    st.download_button(
        label=f"⬇️ Download Residual Boxplot PNG ({dpi} DPI)",
        data=resid_box_png,
        file_name="statcal_online_rem_gls_residual_boxplot.png",
        mime="image/png",
    )
    plt.close(resid_box_fig)

with plot_col2:
    resid_fit_fig = residual_fitted_figure(
        fitted=np.asarray(rem_model.fittedvalues, dtype=float),
        residuals=rem_residuals,
        theme_name=plot_theme,
        title="REM/FGLS Residuals vs Fitted Values",
        width=figure_width,
        height=figure_height,
    )
    st.pyplot(resid_fit_fig)
    resid_fit_png = fig_to_png_bytes(resid_fit_fig, dpi=dpi, transparent_background=transparent_background)
    st.download_button(
        label=f"⬇️ Download Residual vs Fitted PNG ({dpi} DPI)",
        data=resid_fit_png,
        file_name="statcal_online_rem_gls_residual_vs_fitted.png",
        mime="image/png",
    )
    plt.close(resid_fit_fig)


# =====================================================
# TECHNICAL NOTES
# =====================================================

with st.expander("Technical notes on REM/GLS diagnostics", expanded=False):
    st.markdown(
        """
        - **REM/FGLS** is estimated using an entity random-intercept feasible GLS approach with quasi-demeaning.
        - **Breusch-Pagan LM Test** compares CEM and REM. A significant p-value supports the presence of random effects.
        - **Hausman Test** compares REM and FEM. A significant p-value suggests that FEM may be preferred because entity effects may be correlated with regressors.
        - **VIF and tolerance** are used to evaluate multicollinearity among independent variables.
        - **HC1 robust standard errors** help address general heteroskedasticity.
        - **Cluster robust standard errors by entity** help address heteroskedasticity and within-entity dependence.
        - **Driscoll-Kraay standard errors** are useful as a correction when cross-sectional dependence and serial correlation are concerns.
        - **Normality tests** are included as additional residual diagnostics. Non-normal residuals do not automatically invalidate REM, especially in larger samples.
        """
    )


# =====================================================
# EXPORT RESULTS
# =====================================================

st.subheader("Export Results")

metadata_df = pd.DataFrame([{
    "Application": f"{APP_NAME} - {APP_TITLE}",
    "Website": WEBSITE_URL,
    "STATCAL ONLINE Page": STATCAL_ONLINE_URL,
    "Training Data URL": TRAINING_DATA_URL,
    "Source File": source_name,
    "Worksheet": sheet_name,
    "Cross-section Variable": entity_col,
    "Time Variable": time_col,
    "Dependent Variable": dependent_col,
    "Independent Variables": ", ".join(independent_cols),
    "Fixed Effect Structure for Hausman": fixed_effect_type,
    "Main Covariance Type": main_covariance_type,
    "Driscoll-Kraay Lags": dk_lags,
    "Rows Analyzed": len(model_data),
    "Cross-sections": model_data["__entity__"].nunique(),
    "Periods": model_data["__time__"].nunique(),
    "Decimal Digits": decimal_digits,
    "Updated": APP_UPDATED,
}])

excel_sheets = {
    "Metadata": metadata_df,
    "REM Coefficients Main": rem_coef_main,
    "REM Coefficients All SE": rem_coef_all,
    "REM Variance Components": rem_info_df,
    "Model Fit": fit_all,
    "Model Selection Tests": model_selection_tests,
    "VIF Tolerance": vif_df,
    "Independent Correlation": independent_corr.reset_index().rename(columns={"index": "Variable"}),
    "Heteroskedasticity": hetero_summary_df,
    "Glejser Coefficients": glejser_coef_df,
    "Autocorrelation": autocorr_df,
    "Normality": normality_df,
    "Outlier Diagnostics": outlier_df,
    "Model Data": model_data[[entity_col, time_col, dependent_col] + independent_cols],
}

excel_bytes = dataframe_to_excel_bytes(excel_sheets)
st.download_button(
    label="⬇️ Download REM/GLS Panel Regression Results to Excel",
    data=excel_bytes,
    file_name="statcal_online_random_effects_gls_panel_results.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)
