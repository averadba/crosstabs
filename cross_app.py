import io

import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import chi2_contingency, fisher_exact

st.set_page_config(page_title="Categorical Variable Analysis", layout="wide")

st.markdown(
    "<style>#MainMenu {visibility: hidden;} footer {visibility: hidden;}</style>",
    unsafe_allow_html=True,
)

st.title("Categorical Variable Analysis")

st.write(
    "Upload a CSV file, pick the categorical variables to analyze, and the app will build pairwise "
    "cross-tabulations with the appropriate independence test (Chi-square or Fisher's exact) and "
    "Cramér's V as an effect size. This is exploratory analysis; further modelling may be required."
)

with st.expander("Data privacy"):
    st.write(
        "Uploaded data is held in memory for the duration of your session only. On public cloud "
        "platforms some data may be stored temporarily, so for sensitive data use private or "
        "on-premise infrastructure and follow relevant privacy regulations."
    )


@st.cache_data(show_spinner="Reading file...")
def load_csv(raw: bytes, sep: str, encoding: str) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(raw), sep=sep, encoding=encoding)


def detect_categorical(df: pd.DataFrame, max_levels: int) -> list:
    cols = []
    for col in df.columns:
        s = df[col]
        if (
            pd.api.types.is_object_dtype(s)
            or isinstance(s.dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(s)
            or pd.api.types.is_string_dtype(s)
            or (pd.api.types.is_integer_dtype(s) and s.nunique() <= max_levels)
        ):
            cols.append(col)
    return cols


def cramers_v(chi2: float, n: int, shape: tuple) -> float:
    k = min(shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if n > 0 and k > 0 else float("nan")


def analyze_pair(df: pd.DataFrame, col1: str, col2: str) -> dict:
    ct = pd.crosstab(df[col1], df[col2])
    # Drop empty rows/columns (e.g. unused category levels) so the tests don't fail.
    ct = ct.loc[ct.sum(axis=1) > 0, ct.sum(axis=0) > 0]
    result = {"Variable 1": col1, "Variable 2": col2, "Table": ct, "N": int(ct.values.sum()),
              "Test": None, "Statistic": np.nan, "p-value": np.nan, "Cramér's V": np.nan,
              "Expected": None, "Note": ""}

    if ct.shape[0] < 2 or ct.shape[1] < 2:
        result["Note"] = "Test not possible: a variable has fewer than 2 observed levels."
        return result

    chi2, pval, dof, expected = chi2_contingency(ct)
    result["Expected"] = pd.DataFrame(expected, index=ct.index, columns=ct.columns)
    result["Cramér's V"] = cramers_v(chi2, result["N"], ct.shape)
    low_expected = bool(np.any(expected < 5))

    if ct.shape == (2, 2) and low_expected:
        oddsratio, pval = fisher_exact(ct)
        result.update({"Test": "Fisher's exact", "Statistic": oddsratio, "p-value": pval,
                       "Note": "Statistic is the odds ratio (expected counts < 5)."})
    else:
        result.update({"Test": f"Chi-square (df={dof})", "Statistic": chi2, "p-value": pval})
        if low_expected:
            pct = 100 * np.mean(expected < 5)
            result["Note"] = f"{pct:.0f}% of expected counts < 5; Chi-square may be unreliable."
    return result


# --- Sidebar options -------------------------------------------------------
st.sidebar.header("Options")
sep = st.sidebar.selectbox("CSV delimiter", [",", ";", "\t", "|"],
                           format_func=lambda s: {"\t": "Tab"}.get(s, s))
encoding = st.sidebar.selectbox("Encoding", ["utf-8", "latin-1", "utf-16"])
max_levels = st.sidebar.number_input("Max levels for integer columns to count as categorical",
                                     min_value=2, max_value=100, value=10)
alpha = st.sidebar.number_input("Significance level (α)", min_value=0.001, max_value=0.5,
                                value=0.05, step=0.01, format="%.3f")
dropna = st.sidebar.checkbox("Exclude missing values", value=True)
pct_mode = st.sidebar.radio("Show percentages", ["None", "Row %", "Column %", "Total %"])

file = st.file_uploader("Upload a CSV file", type=["csv", "txt"])
if file is None:
    st.stop()

try:
    data = load_csv(file.getvalue(), sep, encoding)
except Exception as e:
    st.error(f"Could not read the file: {e}")
    st.stop()

if data.empty:
    st.warning("The uploaded file contains no rows.")
    st.stop()

st.caption(f"{data.shape[0]:,} rows × {data.shape[1]:,} columns")
with st.expander("Preview data"):
    st.dataframe(data.head(100), use_container_width=True)

categorical_cols = detect_categorical(data, max_levels)
if len(categorical_cols) < 2:
    st.warning("At least two categorical columns are needed for cross-tabulation.")
    st.stop()

selected_cols = st.multiselect("Select categorical variables to analyze", categorical_cols)
if len(selected_cols) < 2:
    st.info("Select at least two variables.")
    st.stop()

df = data[selected_cols].copy()
if not dropna:
    df = df.astype("object").fillna("(missing)")

pairs = [(a, b) for i, a in enumerate(selected_cols) for b in selected_cols[i + 1:]]
results = [analyze_pair(df, a, b) for a, b in pairs]

# --- Summary ---------------------------------------------------------------
st.header("Summary")
summary = pd.DataFrame(
    [{k: r[k] for k in ("Variable 1", "Variable 2", "N", "Test", "Statistic", "p-value",
                        "Cramér's V", "Note")} for r in results]
)
summary["Significant"] = summary["p-value"] < alpha
st.dataframe(
    summary.style.format({"Statistic": "{:.4f}", "p-value": "{:.4g}", "Cramér's V": "{:.3f}"},
                         na_rep="—"),
    use_container_width=True,
    hide_index=True,
)
st.download_button("Download summary (CSV)", summary.to_csv(index=False).encode("utf-8"),
                   "crosstab_summary.csv", "text/csv")
if len(results) > 1:
    st.caption(f"{len(results)} tests were run; consider a multiple-comparison correction "
               f"(e.g. Bonferroni α = {alpha / len(results):.4g}).")

# --- Detailed tables -------------------------------------------------------
st.header("Cross-tabulations")
normalize = {"Row %": "index", "Column %": "columns", "Total %": "all"}.get(pct_mode)

for r in results:
    with st.expander(f"{r['Variable 1']} × {r['Variable 2']}", expanded=len(results) <= 3):
        ct = r["Table"]
        if normalize:
            pct = pd.crosstab(df[r["Variable 1"]], df[r["Variable 2"]], normalize=normalize) * 100
            st.dataframe(pct.style.format("{:.1f}%"), use_container_width=True)
        else:
            st.dataframe(ct, use_container_width=True)

        if r["Test"]:
            c1, c2, c3 = st.columns(3)
            c1.metric(r["Test"], f"{r['Statistic']:.4f}")
            c2.metric("p-value", f"{r['p-value']:.4g}")
            cv = r["Cramér's V"]
            c3.metric("Cramér's V", f"{cv:.3f}")
            if r["p-value"] < alpha:
                st.success(f"Significant association at α = {alpha}.")
            else:
                st.info(f"No significant association at α = {alpha}.")
        if r["Note"]:
            st.warning(r["Note"])
        if r["Expected"] is not None and st.checkbox("Show expected counts",
                                                     key=f"exp_{r['Variable 1']}_{r['Variable 2']}"):
            st.dataframe(r["Expected"].style.format("{:.2f}"), use_container_width=True)
