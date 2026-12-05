import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

# ==============================================================================
# GLOBAL CONSTANTS (ثوابت المشروع - لا تعدلوها)
# ==============================================================================
SPLIT_SEED = 2026
TEAM_SEED = 2042  # 2026 + Team 16


# ==============================================================================
# PART 1: INGESTION, SPLIT & ELIGIBILITY (شغل الطالب 1)
# ==============================================================================
def load_and_merge_hotels(h1_path, h2_path):

    # Read files
    df_h1 = pd.read_csv(h1_path)
    df_h2 = pd.read_csv(h2_path)

    # Hotel source
    df_h1["hotel_source"] = "H1"
    df_h2["hotel_source"] = "H2"

    # Record IDs
    h1_ids = []

    for i in range(len(df_h1)):
        h1_ids.append("H1_" + str(i))

    df_h1["record_id"] = h1_ids

    h2_ids = []

    for i in range(len(df_h2)):
        h2_ids.append("H2_" + str(i))

    df_h2["record_id"] = h2_ids

    # Merge
    df_combined = pd.concat([df_h1, df_h2], ignore_index=True)

    return df_combined

def split_dev_test(df_combined, seed=SPLIT_SEED):
    # Variables to use: dev_df, test_df, dev_ids, test_ids
    dev_df, test_df = pd.DataFrame(), pd.DataFrame()
    return dev_df, test_df


def get_task_features(task_type):
    # task_type: 'classification', 'regression', or 'clustering'
    # Variables to use: num_cols, cat_cols, target_col
    num_cols, cat_cols, target_col = [], [], None
    return num_cols, cat_cols, target_col

def build_cat_branch(min_freq=0.01):
    # Variables to use: cat_imputer, cat_encoder, cat_pipeline
    cat_pipeline = Pipeline(steps=[])
    return cat_pipeline
# ==============================================================================
# PART 2: OUTLIERS, FEATURE ENGINEERING & BRANCHES (شغلك أنت - الطالب 2)
# ==============================================================================
def handle_outliers(df_train, df_val, num_cols):
    # Variables to use: iqr_bounds, df_train_clean, df_val_clean
    df_train_clean = df_train.copy()
    df_val_clean = df_val.copy()

    iqr_bounds = {}

    for col in num_cols:
        Q1 = df_train_clean[col].quantile(0.25)
        Q3 = df_train_clean[col].quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        iqr_bounds[col] = (lower_bound, upper_bound)

        df_train_clean[col] = df_train_clean[col].clip(
            lower=lower_bound, upper=upper_bound
        )

        df_val_clean[col] = df_val_clean[col].clip(
            lower=lower_bound, upper=upper_bound
        )

    return df_train_clean, df_val_clean


def engineer_features(df):
    # Variables to use: df_eng (add the 5 engineered features here)
    df_eng = df.copy()
    return df_eng


def build_num_branch(impute_strategy="median", scale_strategy="standard"):
    # Variables to use: num_imputer, num_scaler, num_pipeline
    num_pipeline = Pipeline(steps=[])
    return num_pipeline

# ==============================================================================
# PART 3: FULL PIPELINE, GRID SEARCH & TRACING (شغل الطالب 3)
# ==============================================================================
def build_preprocessor(
    num_cols,
    cat_cols,
    impute_strategy="median",
    scale_strategy="standard",
    min_freq=0.01,
):
    # Variables to use: preprocessor (ColumnTransformer)
    preprocessor = ColumnTransformer(transformers=[])
    return preprocessor


def run_grid_search(dev_df, task_type, seed=SPLIT_SEED):
    # Variables to use: param_grid, grid_search, cv_results_df, best_params
    cv_results_df, best_params = pd.DataFrame(), {}
    return cv_results_df, best_params


def trace_records(pipeline, dev_df, team_seed=TEAM_SEED):
    # Variables to use: sample_records, trace_table
    trace_table = pd.DataFrame()
    return trace_table
