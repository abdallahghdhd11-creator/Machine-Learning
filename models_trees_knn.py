from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from preprocessing import TEAM_SEED


def get_models_and_grids(task="classification", random_state=TEAM_SEED):

    knn_params = {"model__n_neighbors": [5, 11, 21],"model__weights": ["uniform", "distance"],"model__metric":["euclidean","manhattan"]}

    tree_params = {
        "model__max_depth": [1, 5, 10, 15],"model__min_samples_split": [2, 5, 10],"model__min_samples_leaf": [1, 2, 4]
    }

    forest_params = {
        "model__n_estimators": [50, 100, 200],"model__max_features": ["sqrt", 0.5, 1.0],"model__max_depth": [5, 10, None]
    }

    if task == "classification":

        knn_model = KNeighborsClassifier(n_jobs=-1)

        tree_params["model__criterion"] = ["gini", "entropy"]
        tree_model = DecisionTreeClassifier(random_state=random_state)

        forest_model = RandomForestClassifier(
            random_state=random_state,
            bootstrap=True
        )

    elif task == "regression":

        knn_model = KNeighborsRegressor(n_jobs=-1)
        tree_model = DecisionTreeRegressor(random_state=random_state)
        forest_model = RandomForestRegressor(
            random_state=random_state,
            bootstrap=True      )

    else:
        raise ValueError("Invalid task.")

    return {
        "KNN": {
            "model": knn_model,
            "params": knn_params
        },
        "Tree": {
            "model": tree_model,
            "params": tree_params
        },
        "RandomForest": {
            "model": forest_model,
            "params": forest_params
        }
    }
