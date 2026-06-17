# STATCAL ONLINE - Random Effects GLS Panel Data Analyzer

A Python Streamlit application for Random Effect Model estimation using random-effects GLS/FGLS in panel data analysis.

## Main Features

- Upload Excel data
- Training data link
- Select cross-section/entity variable and time/period variable
- Select one dependent variable and multiple independent variables
- Flexible entity and time filtering
- Manual row selection
- Random Effect Model estimation using Feasible GLS / quasi-demeaning
- Breusch-Pagan LM Test for CEM vs REM
- Hausman Test for REM vs FEM
- VIF and tolerance
- Heteroskedasticity diagnostics: Breusch-Pagan, White, Glejser
- Autocorrelation diagnostics: Durbin-Watson, Runs Test, panel residual AR(1) diagnostic
- Standard errors:
  - Classical FGLS
  - HC1 robust
  - Cluster robust by entity
  - Driscoll-Kraay
- Residual outlier and influence diagnostics
- Residual boxplot and residuals vs fitted plot
- Export PNG and Excel outputs

## Run

```bash
pip install -r requirements.txt
python -m streamlit run main.py
```
