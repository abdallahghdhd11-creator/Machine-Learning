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
    df_h1 = pd.read_csv(h1_path)
    df_h2 = pd.read_csv(h2_path)

    df_h1["hotel_source"] = "H1"
    df_h2["hotel_source"] = "H2"

    
    list1 = []
    for i in range(len(df_h1)):
        list1.append("H1_" + str(i))
    df_h1["record_id"] = list1

    
    list2 = []
    for i in range(len(df_h2)):
        list2.append("H2_" + str(i))
    df_h2["record_id"] = list2

    
    df_combined = pd.concat([df_h1, df_h2], ignore_index=True)

    return df_combined

def split_dev_test(df_combined, seed=SPLIT_SEED):
    from sklearn.model_selection import train_test_split

    original_columns = df_combined.drop(columns=["hotel_source", "record_id"]).columns.tolist()

    groups = df_combined.groupby(original_columns, dropna=False).ngroup()

    dev_groups, test_groups = train_test_split(
        groups.drop_duplicates(),
        test_size=0.2,
        random_state=seed
    )

    dev_df = df_combined[groups.isin(dev_groups)].copy()
    test_df = df_combined[groups.isin(test_groups)].copy()

    return dev_df, test_df


def get_task_features(task_type):
    num_cols = [
        "LeadTime",
        "ArrivalDateYear",
        "ArrivalDateWeekNumber",
        "ArrivalDateDayOfMonth",
        "StaysInWeekendNights",
        "StaysInWeekNights",
        "Adults",
        "Children",
        "Babies",
        "PreviousCancellations",
        "PreviousBookingsNotCanceled",
        "RequiredCarParkingSpaces",
        "TotalOfSpecialRequests"
    ]

    cat_cols = [
        "ArrivalDateMonth",
        "Meal",
        "MarketSegment",
        "DistributionChannel",
        "IsRepeatedGuest",
        "ReservedRoomType",
        "CustomerType",
        "hotel_source"
    ]

    if task_type == "classification":
        target_col = "IsCanceled"
    elif task_type == "regression":
        target_col = "ADR"
    elif task_type == "clustering":
        target_col = None
    else:
        raise ValueError("Invalid task type")

    return num_cols, cat_cols, target_col

def build_cat_branch(min_freq=0.01):
    
    imputer = SimpleImputer(strategy="most_frequent")

    
    encoder = OneHotEncoder(
        min_frequency=min_freq,
        handle_unknown="infrequent_if_exist"
    )

    steps = [
        ("imputer", imputer),
        ("encoder", encoder)
    ]

    pipeline = Pipeline(steps=steps)

    return pipeline
# ==============================================================================
# PART 2: OUTLIERS, FEATURE ENGINEERING & BRANCHES (شغلك أنت - الطالب 2)
# ==============================================================================
def handle_outliers(df_train, df_val, num_cols):
    # Variables to use: iqr_bounds, df_train_clean, df_val_clean
    df_train_clean = df_train.copy()
    df_val_clean = df_val.copy()
    #Store IQR bounds for each numarical column
    iqr_bounds = {}
    #Calculate Q1 and Q3 using training data only
    for col in num_cols:
      Q1 = df_train_clean[col].quantile(0.25)
      Q3 = df_train_clean[col].quantile(0.75)
      #calculat IQR
      IQR = Q3 - Q1

      #calculat lower and upper bounds
      lower_bound = Q1 - 1.5 * IQR
      upper_bound = Q3 + 1.5 * IQR

      #save bounds
      iqr_bounds[col] = (lower_bound , upper_bound)

      #Apply capping to training data
      df_train_clean[col] = df_train_clean[col].clip(lower = lower_bound , upper = upper_bound)

      #Applay the same bound to validation data
      df_val_clean[col] = df_val_clean[col].clip(lower = lower_bound , upper = upper_bound)

    return df_train_clean , df_val_clean


def engineer_features(df):
    # Variables to use: df_eng (add the 5 engineered features here)
    df_eng = df.copy()
    # 1. Combined numerical feature
    # Total number of nights
    df_eng["total_nights"] = (
        df_eng["StaysInWeekendNights"] +
        df_eng["StaysInWeekNights"]
    )


    # 2. Ratio feature
    # Historical cancellation rate
    previous_total = (
        df_eng["PreviousCancellations"] +
        df_eng["PreviousBookingsNotCanceled"]
    )
   


    df_eng["previous_cancel_rate"] = (
        df_eng["PreviousCancellations"] /
        previous_total.replace(0, np.nan)
    )

    # 3. Temporal feature
    # Arrival season
    season_map = {
        "December": "Winter",
        "January": "Winter",
        "February": "Winter",
        "March": "Spring",
        "April": "Spring",
        "May": "Spring",
        "June": "Summer",
        "July": "Summer",
        "August": "Summer",
        "September": "Autumn",
        "October": "Autumn",
        "November": "Autumn"
    }
    
    df_eng["arrival_season"] = (
        df_eng["ArrivalDateMonth"].map(season_map)
    )


    # 4. Interaction feature
    # Lead time multiplied by total nights
    df_eng["leadtime_nights_interaction"] = (
        df_eng["LeadTime"] * df_eng["total_nights"]
    )

    # 5. Original EDA-driven feature
    # Whether the booking has at least one special request
    df_eng["has_special_requests"] = (
        df_eng["TotalOfSpecialRequests"] > 0
    ).astype(int)
    
    return df_eng


def build_num_branch(impute_strategy="median", scale_strategy="standard"):

    # Step 1: Handle missing numerical values
    num_imputer = SimpleImputer(strategy=impute_strategy)

    # Step 2: Choose scaling method
    if scale_strategy == "standard":
        num_scaler = StandardScaler()

    elif scale_strategy == "minmax":
        num_scaler = MinMaxScaler()

    elif scale_strategy == "none":
        num_scaler = "passthrough"

    else:
        raise ValueError("Invalid scale strategy")

    # Step 3: Build numerical pipeline
    num_pipeline = Pipeline(steps=[
        ("imputer", num_imputer),
        ("scaler", num_scaler)
    ])

    return num_pipeline

# ==============================================================================
# PART 3: FULL PIPELINE, GRID SEARCH & TRACING (شغل الطالب 3)
# ==============================================================================
def build_preprocessor(num_cols,cat_cols,impute_strategy="median",scale_strategy="standard",min_freq=0.01):

    # Variables to use: preprocessor (ColumnTransformer)
    obj_cat = build_cat_branch(min_freq)
    obj_num = build_num_branch(impute_strategy,scale_strategy)


    preprocessor = ColumnTransformer(transformers=
    [("num",obj_num,num_cols),("cat",obj_cat,cat_cols)]
    , remainder= "drop")
    return preprocessor


def run_grid_search(dev_df, task_type, seed=SPLIT_SEED):
    # Variables to use: param_grid, grid_search, cv_results_df, best_params
    dev_eng = engineer_features(dev_df)
    num_cols, cat_cols, target_col = get_task_features(task_type)
    num_cols = num_cols + ["total_nights","previous_cancel_rate","leadtime_nights_interaction","has_special_requests"]
    cat_cols = cat_cols + ["arrival_season"]
    preprocessor = build_preprocessor(num_cols, cat_cols)

    cv_results_df, best_params = pd.DataFrame(), {}
    return cv_results_df, best_params


def trace_records(pipeline, dev_df, team_seed=TEAM_SEED):
    # Variables to use: sample_records, trace_table
    trace_table = pd.DataFrame()
    return trace_table
