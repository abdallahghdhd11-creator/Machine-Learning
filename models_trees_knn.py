from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from preprocessing import TEAM_SEED


def get_models_and_grids(task="classification", random_state=TEAM_SEED):
    
    knn_params = {"model__n_neighbors": [5, 11, 21],"model__weights": ["uniform", "distance"],"model__metric": ["euclidean", "manhattan"]}

    if task == "classification":
        knn_model = KNeighborsClassifier( n_jobs=-1 )
    elif task == "regression":
        knn_model = KNeighborsRegressor( n_jobs=-1)
    else:
        raise ValueError("Invalid task, expected classification or regression.")

    return { "KNN": { "model": knn_model,"params": knn_params } }
