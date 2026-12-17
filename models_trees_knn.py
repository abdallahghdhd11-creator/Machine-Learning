def get_models_and_grids(task="classification", random_state=TEAM_SEED):
    models = {}

    if task == "classification":
        models["KNN"] = {"model": KNeighborsClassifier(n_jobs=-1),
            "params": {
                "model__n_neighbors": [5, 11, 21],
                "model__weights": ["uniform", "distance"],
                "model__metric": ["euclidean", "manhattan"]
                     }  
                }

    elif task == "regression":
        models["KNN"] = {"model": KNeighborsRegressor( n_jobs=-1),
            "params": {
                "model__n_neighbors": [5, 11, 21],
                "model__weights": ["uniform", "distance"],
                "model__metric": ["euclidean", "manhattan"]
                    }
            }
    else:
        raise ValueError("Invalid task  expected classification or regression.")

    return models


if __name__ == "__main__":
    clf = get_models_and_grids(task="classification")
    print("Classification KNN:", clf["KNN"]["model"])

    reg = get_models_and_grids(task="regression")
    print("Regression KNN:", reg["KNN"]["model"])
