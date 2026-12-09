# Phase 1 Findings Summary & Decision Log
**Course:** DS230 Machine Learning | **Team:** Razan Saadi, Yousef Akram, Abdallah Nader

---

## Overview
After auditing all 119,390 booking records across `H1.csv` (Resort Hotel) and `H2.csv` (City Hotel), we built a leak-free preprocessing workflow tailored for cancellation prediction, ADR regression, and booking clustering. Below are the five most consequential decisions we made during Phase 1 and the limitations that remain for Phase 2.

---

## Top 5 Consequential Preprocessing Decisions

### 1. Preventing Data Leakage via Strict Prediction-Time Eligibility
* **Decision:** We excluded `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `DepositType` (where post-booking updates occur), and `ADR` (for classification and clustering) from the input feature lists.
* **Evidence & Impact:** `ReservationStatus` directly encodes whether a booking was canceled or checked-out, which would give near-100% fake accuracy. Removing post-booking variables ensures our models rely only on information genuinely available at initial booking time.

### 2. Group-Aware Splitting & Cross-Validation (`GroupKFold`)
* **Decision:** We retained exact duplicate booking profiles (which represent real group or agency bulk bookings) rather than deleting them, and grouped identical raw profiles together during the 80/20 split (`SPLIT_SEED = 2026`) and 3-fold `GridSearchCV`.
* **Evidence & Impact:** Keeping duplicate profiles inside the same fold prevents identical rows from appearing in both training and validation folds simultaneously, avoiding optimistic CV scores.

### 3. Training-Only IQR Outlier Clipping Instead of Row Deletion
* **Decision:** Rather than dropping extreme values in `LeadTime` and `ADR`, we computed IQR upper/lower bounds strictly on `dev_df` and clipped extreme values across both development and test sets.
* **Evidence & Impact:** Dropping outliers would shrink the dataset and delete valid luxury or long-advance bookings. Clipping preserved all 95,468 development rows while stopping extreme spikes from distorting linear models.

### 4. Median Imputation + StandardScaler + Rare-Category Grouping
* **Decision:** Based on our 8-configuration `GridSearchCV` results (`F20`–`F21`), we selected `SimpleImputer(strategy="median")` paired with `StandardScaler` for numerical columns, and `OneHotEncoder(min_frequency=0.005, handle_unknown="infrequent_if_exist")` for categoricals.
* **Evidence & Impact:** Because `LeadTime` and stay durations are heavily right-skewed, median imputation resisted outlier pull better than the mean, and `StandardScaler` outperformed `MinMaxScaler` on both `LogisticRegression` (Macro-F1) and `Ridge` (MAE). Merging rare categories below 0.5% reduced sparse dimensionality without losing predictive signal.

### 5. Domain-Driven Feature Engineering & Compact Clustering Space
* **Decision:** We engineered five new features (`total_nights`, `previous_cancel_rate`, `leadtime_nights_interaction`, `has_special_requests`, and `arrival_season`) for supervised tasks (`F22`), while restricting clustering (`F18`–`F19`) to 8 standardized numerical features.
* **Evidence & Impact:** Adding the engineered features improved validation `Macro-F1` over the raw baseline, especially `previous_cancel_rate` and `has_special_requests`. For unsupervised clustering, keeping 8 scaled numerical features prevented `LeadTime` from dominating Euclidean distances while avoiding the curse of dimensionality caused by large one-hot blocks.

---

## Remaining Limitations & Next Steps (Phase 2)
1. **Linear Diagnostic Bias:** In Phase 1, we evaluated preprocessing choices using linear models (`LogisticRegression` and `Ridge`). Non-linear tree ensembles (like Random Forest or Gradient Boosting) in Phase 2 may interact differently with skewness and feature interactions.
2. **Retrospective ADR Modeling:** `ADR` in historical snapshots reflects the final recorded daily rate rather than the initial quoted rate; regression models in Phase 2 must account for seasonal and room-type volatility.
3. **High-Cardinality `Country` and `Agent` Fields:** Grouping rare categories with `min_frequency=0.005` lumps many smaller countries together; target encoding or frequency encoding could be explored carefully inside CV folds in Phase 2.
