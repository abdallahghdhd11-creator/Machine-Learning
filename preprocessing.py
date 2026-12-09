import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold


# global
# team 16 
SPLIT_SEED = 2026
TEAM_SEED = 2042

#PART1:INGESTION SPLIT & ELIGIBILITY (رزان1)

def load_and_merge_hotels(h1_path, h2_path):
    df_h1 = pd.read_csv(h1_path)
    df_h2 = pd.read_csv(h2_path)

    df_h1["hotel_source"] = "H1"
    df_h2["hotel_source"] = "H2"

    
    list1 = []
    for i in range(len(df_h1 )):
        list1.append("H1_"+ str(i))
    df_h1["record_id"] = list1

    list2 = []
    for i in range(len( df_h2)):
        list2.append("H2_"+ str(i))
    df_h2["record_id"] =list2

    df_combined = pd.concat([df_h1, df_h2], ignore_index=True)
    return df_combined

def split_dev_test(df_combined, seed=SPLIT_SEED):

    from sklearn.model_selection import train_test_split

    original_columns = df_combined.drop(columns=["hotel_source", "record_id"]).columns.tolist()
    groups = df_combined.groupby(original_columns, dropna=False).ngroup()

    dev_groups, test_groups = train_test_split(groups.drop_duplicates(),
        test_size=0.2,
        random_state=seed)

    dev_df = df_combined[groups.isin(dev_groups)].copy()
    test_df = df_combined[groups.isin(test_groups)].copy()

    return dev_df, test_df


def get_task_features(task_type):

    num_cols = ["LeadTime",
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
        "TotalOfSpecialRequests"]

    cat_cols =["ArrivalDateMonth",
        "Meal",
        "MarketSegment",
        "DistributionChannel",
        "IsRepeatedGuest",
        "ReservedRoomType",
        "CustomerType",
        "hotel_source"]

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

    encoder = OneHotEncoder( min_frequency=min_freq,
        handle_unknown="infrequent_if_exist")

    steps = [("imputer", imputer),("encoder", encoder)]
    pipeline = Pipeline(steps=steps)
    return pipeline

#PART2:OUTLIERS FEATURE ENGINEERING (يوسف 2)
def handle_outliers(df_train, df_val, num_cols):
    df_train_clean = df_train.copy()
    df_val_clean = df_val.copy()

    iqr_bounds = {}
    for col in num_cols:
      Q1 = df_train_clean[col].quantile(0.25)
      Q3 = df_train_clean[col].quantile(0.75)
      IQR = Q3 - Q1

      lower_bound = Q1 - 1.5 * IQR
      upper_bound = Q3 + 1.5 * IQR

      iqr_bounds[col] = (lower_bound , upper_bound)
      df_train_clean[col] = df_train_clean[col].clip(lower = lower_bound , upper = upper_bound)

      df_val_clean[col] = df_val_clean[col].clip(lower = lower_bound , upper = upper_bound)
    return df_train_clean , df_val_clean


def engineer_features(df):

    df_eng = df.copy()

    df_eng["total_nights"] = (df_eng["StaysInWeekendNights"] + df_eng["StaysInWeekNights"])

    previous_total = (df_eng["PreviousCancellations"] + df_eng["PreviousBookingsNotCanceled"])
   
    df_eng["previous_cancel_rate"] = (df_eng["PreviousCancellations"]/previous_total.replace(0, np.nan))

    season_map = {"December": "Winter","January": "Winter",
        "February": "Winter",
        "March": "Spring",
        "April": "Spring",
        "May": "Spring",
        "June": "Summer",
        "July": "Summer",
        "August": "Summer",
        "September": "Autumn",
        "October": "Autumn",
        "November": "Autumn"}
    
    df_eng["arrival_season"] = (df_eng["ArrivalDateMonth"].map(season_map))
    df_eng["leadtime_nights_interaction"] = (df_eng["LeadTime"] * df_eng["total_nights"])
    df_eng["has_special_requests"] = (df_eng["TotalOfSpecialRequests"]>0).astype(int)
    
    return df_eng

def build_num_branch(impute_strategy="median", scale_strategy="standard"):

    num_imputer = SimpleImputer(strategy=impute_strategy)
    if scale_strategy == "standard":
        num_scaler = StandardScaler()

    elif scale_strategy == "minmax":
        num_scaler = MinMaxScaler()

    elif scale_strategy == "none":
        num_scaler = "passthrough"

    else:
        raise ValueError("Invalid scale strategy")

    num_pipeline = Pipeline(steps=[("imputer", num_imputer),("scaler", num_scaler)])
    return num_pipeline

#PART3:FULL PIPELINE(عبدالله 3)

def build_preprocessor(num_cols,cat_cols,impute_strategy="median",scale_strategy="standard",min_freq=0.01):

    obj_cat = build_cat_branch(min_freq)
    obj_num = build_num_branch(impute_strategy,scale_strategy)

    preprocessor = ColumnTransformer(transformers=[("num",obj_num,num_cols),("cat",obj_cat,cat_cols)], remainder= "drop")
    return preprocessor


def run_grid_search(dev_df, task_type, seed=SPLIT_SEED):
    dev_eng = engineer_features( dev_df)

    num_cols,cat_cols,target_col =get_task_features(task_type)
    if target_col is None:
        raise ValueError("grid search requires a supervised task ('classification' or 'regression')")

    num_cols = num_cols + ["total_nights","previous_cancel_rate","leadtime_nights_interaction","has_special_requests"]
    cat_cols = cat_cols + ["arrival_season"]
    preprocessor = build_preprocessor(num_cols, cat_cols)


    y = dev_eng[target_col]
    original_cols = dev_df.drop(columns=["hotel_source", "record_id"]).columns.tolist()
    groups = dev_df.groupby(original_cols, dropna=False).ngroup()

    if task_type == "classification":
        estimator = LogisticRegression(max_iter=1000, random_state=seed)
        scoring = "roc_auc"
    elif task_type == "regression":
        estimator = Ridge(random_state=seed)
        scoring = "neg_root_mean_squared_error"
    else:
        raise ValueError(f"Unsupported task_type: {task_type}")
    
    full_pipeline = Pipeline(steps=[("preprocessor", preprocessor),
        ("model", estimator)])


    param_grid = {"preprocessor__num__imputer__strategy": ["median", "mean"],
        "preprocessor__num__scaler": [StandardScaler(), MinMaxScaler()],
        "preprocessor__cat__encoder__min_frequency": [0.005, 0.02]}


    cv = GroupKFold(n_splits=3)
    grid_search = GridSearchCV(estimator=full_pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        refit=True)
    grid_search.fit(dev_eng, y, groups=groups)


    cv_results_df = (pd.DataFrame(grid_search.cv_results_)
        .sort_values("rank_test_score")
        .reset_index(drop=True))
    best_params = grid_search.best_params_

    return cv_results_df, best_params


def trace_records(pipeline, dev_df, team_seed=TEAM_SEED):

    dev_eng =  engineer_features(dev_df)
    sample_records =  dev_eng.sample(n=3, random_state=team_seed).copy()

    preprocessor =  pipeline.named_steps["preprocessor"]
    transformed = preprocessor.transform(sample_records)
    if hasattr(transformed, "toarray"):
        transformed =  transformed.toarray()
 
    feature_names =  preprocessor.get_feature_names_out() 
    trace_table = pd.DataFrame(transformed, columns=feature_names)
    
    trace_table.insert (0, "record_id", sample_records["record_id"].values)
    trace_table ["predicted_output"] = pipeline.predict(sample_records)
  
    return trace_table
