# Predicting NYC Airbnb Prices: A Statistical Data Mining Pipeline

STAT 411 (Statistical Data Mining) term project by Selin Deniz, Department of Statistics, Middle East Technical University, Fall 2026.

The project explains and predicts the nightly price of 48,870 New York City Airbnb listings from 2019. It runs the full pipeline from the course: data cleaning, missing-data analysis and imputation, exploratory and confirmatory analysis, feature engineering and selection, dimension reduction, and linear and regularized regression.

## Main results

- **Room type** has the largest effect on price (Kruskal–Wallis η² = 0.46): the median is USD 160 for an entire home, USD 70 for a private room and USD 45 for a shared room.
- **Manhattan** is 33% to 77% more expensive than Brooklyn within every room type.
- **Host size** has opposite effects by room type: large hosts charge more for entire homes and less for shared rooms. The model captures this with an interaction term.
- **Model accuracy** on a test set of unseen hosts: the linear models explain 57% of the variance in log price, with a median absolute error of about USD 32.

| Model | Test RMSE (log) | Test R² | Median AE (USD) |
| --- | --- | --- | --- |
| OLS, all features | 0.457 | 0.571 | 31.6 |
| OLS, selected features (final model) | 0.459 | 0.567 | 32.2 |
| OLS, 20 principal components | 0.500 | 0.486 | 37.2 |
| Ridge | 0.457 | 0.570 | 31.8 |
| Lasso | 0.457 | 0.571 | 31.7 |
| Elastic Net | 0.457 | 0.570 | 31.8 |

## Repository layout

| Path | Contents |
| --- | --- |
| `411_project.ipynb` | The full analysis with outputs, in sections A–G of the project guideline |
| `411_project.py` | The same analysis as a plain Python script |
| `data/AB_NYC_2019.csv` | Raw data ([Kaggle: New York City Airbnb Open Data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data)) |
| `data/AB_NYC_clean.csv`, `AB_NYC_missing.csv`, `AB_NYC_imputed.csv` | Data after cleaning, after simulated missingness, and after imputation (written by the code) |
| `figures/` | All figures (written by the code) |
| `report/STAT411_report.pdf`, `.docx` | The report (IEEE conference format, A4, 7 pages) |
| `report/build_docx.py`, `report/report_final.md`, `report/ieee_template_a4.docx` | Script, text and IEEE A4 conference template used to build the Word report |

## How to run

Python 3.14 was used. Install the packages and run the script from the project folder:

```bash
pip install -r requirements.txt
python 411_project.py
```

A full run takes about 20 to 25 minutes, mostly for the forward feature selection and the t-SNE/UMAP tuning. Every random step uses the seed 411, so the results are reproducible. You can also open `411_project.ipynb` in Jupyter and run all cells.

## Pipeline

1. **Cleaning.**
   - Duplicate, format and consistency checks.
   - 25 invalid rows deleted (price 0, minimum stay over 365 nights).
   - Structural missing values in the review columns set to their true value.
2. **Missing data.**
   - Missingness simulated with seed 411: MCAR for minimum nights (6%) and reviews per month (8%); MAR on host size for availability (8%).
   - Mechanism identified with univariate tests, logistic regression and Little's MCAR test.
   - Median, k-NN, iterative random forest and random-forest predictive mean matching (PMM) compared against the hidden true values. RF + PMM was chosen because it keeps the distributions.
3. **Exploratory and confirmatory analysis.**
   - Descriptive statistics, histograms, box plots, scatter plots and a correlation matrix.
   - Chi-square test, Cramér's V and odds ratio.
   - Kruskal–Wallis with Dunn's test, Mann–Whitney with the Hodges–Lehmann estimate, and Spearman's correlation, after the ANOVA assumptions failed.
4. **Features.**
   - Train/test split grouped by host, so that no host appears in both sets.
   - New features: distance to Times Square, title keywords, bedrooms stated in the title, review and booking flags, and a room type × host-size interaction.
   - Filter, wrapper and Lasso selection; the final set keeps the 13 feature groups chosen by all three.
   - PCA, plus t-SNE and UMAP tuned over three settings each.
5. **Models.**
   - OLS with Box–Cox, Breusch–Pagan, VIF and Cook's distance checks, and HC3 robust standard errors.
   - Principal component regression.
   - Ridge, Lasso and Elastic Net tuned by grouped 5-fold cross-validation.
   - Five multiple imputations pooled with Rubin's rules as a sensitivity check.
   - Test-set evaluation on the log scale and in USD, using Duan's smearing.

## AI tool usage

Claude (Anthropic, Claude Opus 5.5, via Claude Code) was used to plan the analysis, write and debug the code, design the figures and draft the report text. The author made the analytical decisions, checked the outputs and edited the report.
