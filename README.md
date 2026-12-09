# DS230 Machine Learning - Final Project (Phase 1)
**Intelligent Hospitality Analytics: Hotel Booking Demand Preprocessing**  
Jordan University of Science and Technology (JUST) — Fall 2026/2027  
**Instructor:** Dr. Mostafa Z. Ali

---

## Project Overview
1. **Cancellation Classification** (`IsCanceled`)
2. **ADR Regression** (`ADR` - Average Daily Rate)
3. **Unsupervised Clustering** (Booking profiles without targets)

---

## Team Members & Responsibilities
* **Razan Saadi (Part 1 — Data Gatekeeper & Categorical Encoding):**
  * Implemented `load_and_merge_hotels`, `split_dev_test` (80/20 stratified split with `SPLIT_SEED = 2026`), `get_task_features`, and `build_cat_branch`.
  * Handled duplicate auditing, Data Dictionary, Eligibility Matrix (leakage investigation), EDA plots (`F01`–`F04`), categorical encoding comparisons (`F11`–`F12`), and Independent Learning (`QuantileTransformer`).
* **Yousef Akram (Part 2 — Numerical Cleaning, Scaling & Feature Engineering):**
  * Implemented `handle_outliers` (IQR clipping fitted on dev only), `engineer_features` (creating 5 non-trivial features without target leakage), and `build_num_branch`.
  * Conducted missingness & outlier experiments (`F09`–`F10`), scaling and Euclidean distance/neighbor shift checks (`F13`–`F14`), and feature collinearity/utility analysis (`F15`–`F17`).
* **Abdallah Nader (Part 3 — Pipeline Integration, GridSearchCV & Numerical Tracing):**
  * Implemented `build_preprocessor` (`ColumnTransformer`), `run_grid_search` (3-fold `GroupKFold` CV across 8 preprocessing combinations), and `trace_records` (`TEAM_SEED = 2042`).
  * Produced categorical/temporal EDA (`F05`–`F08`), clustering space diagnostics (`F18`–`F19`), GridSearchCV & feature-set comparisons (`F20`–`F22`), output shape checks, and manual numerical tracing/assertions.

---

## Environment & Libraries Used
The code was developed and tested using Python 3.11+ (Google Colab & local Fedora/Windows environments) with the following libraries:
* `pandas` (>= 2.0.0) — Data loading, merging, grouping, and summary tables.
* `numpy` (>= 1.24.0) — Vectorized math, Euclidean distance checks, and random seeding.
* `scikit-learn` (>= 1.3.0) — `Pipeline`, `ColumnTransformer`, `SimpleImputer`, `StandardScaler`, `MinMaxScaler`, `OneHotEncoder`, `QuantileTransformer`, `GridSearchCV`, `GroupKFold`, `LogisticRegression`, and `Ridge`.
* `matplotlib` (>= 3.7.0) & `seaborn` (>= 0.12.0) — Exploratory plots, heatmaps, and diagnostic figures (`F01`–`F22`).

---

## How to Run the Project
1. **Download Raw Data:** Obtain the original `H1.csv` (40,060 rows) and `H2.csv` (79,330 rows) from Antonio, de Almeida & Nunes (2019), *Data in Brief* 22, 41–49 ([PMC6297060](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/)). *(Raw CSV files are excluded from this repository per submission guidelines).*
2. **Place Files in Working Directory:** Put `H1.csv`, `H2.csv`, `preprocessing.py`, and `Phase1.ipynb` in the same folder (or `/content/` on Google Colab).
3. **Execute Notebook:** Open `Phase1.ipynb` and run all cells from top to bottom (`Runtime -> Run all`). All output shapes, figures (`F01`–`F22`), and sanity assertions will execute automatically.

---

## Repository Structure
* `Phase1.ipynb` — Main executable notebook containing narrative analysis, all figures (`F01`–`F22`), independent learning plot, and verification checks.
* `preprocessing.py` — Modular preprocessing script containing 10 reusable functions across the three team roles.
* `dev_ids.csv` & `test_ids.csv` — Saved record IDs for the reproducible 80/20 split (`SPLIT_SEED = 2026`).
* `data_dictionary.csv` & `eligibility_matrix.csv` — Full schema documentation and leakage audit tables.
* `Findings_Summary.md` — Concise report summarizing our five most consequential decisions and remaining limitations.
* `README.md` — Project documentation, setup guide, and references.

---

## References, Learning Resources & Disclosure
* **Dataset Source:** Antonio, N., de Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets*. Data in Brief, 22, 41–49. DOI: `10.1016/j.dib.2018.11.126`.
* **Course Lectures & Slides:** Dr. Mostafa Z. Ali's DS230 lecture slides on Data Preprocessing, Leakage Prevention, Feature Scaling, and Scikit-Learn Pipelines (Fall 2026).
* **YouTube Tutorials Consulted:**
  * *StatQuest with Josh Starmer* — Conceptual intuition behind `StandardScaler` vs `MinMaxScaler`, Cross-Validation, and Macro-F1 metrics.
  * *Krish Naik / CampusX* — Practical tutorials on `ColumnTransformer`, handling unseen categories in `OneHotEncoder`, and preventing data leakage inside `Pipeline`.
* **AI Assistance Disclosure (Per Course Rules):** We used AI assistants (ChatGPT / Gemini) strictly as a learning aid to clarify Scikit-Learn syntax (such as parameter naming inside nested `ColumnTransformer` grids and `GroupKFold` grouping logic) and to save time debugging shape mismatches. All code logic, experiments, manual trace calculations, and analytical interpretations were written, verified, and tested by our team.
