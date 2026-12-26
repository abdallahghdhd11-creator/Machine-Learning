from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.svm import LinearSVR, LinearSVC
from preprocessing import TEAM_SEED


def get_models_and_grids(task="classification", random_state=TEAM_SEED):

    if task == "regression":
        return {
            "OLS": {
                "model": LinearRegression(),
                "params": {}
            },
            "Ridge": {
                "model": Ridge(),
                "params": {
                    "model__alpha": [0.01, 0.1, 1, 10, 100]
                }
            },
            "Lasso": {
                "model": Lasso(max_iter=20000),
                "params": {
                    "model__alpha": [0.001, 0.01, 0.1, 1, 10]
                }
            },
            "ElasticNet": {
                "model": ElasticNet(max_iter=5000),
                "params": {
                    "model__alpha": [0.01, 0.1, 1],
                    "model__l1_ratio": [0.1, 0.5, 0.9]
                }
            },
            "LinearSVR": {
                "model": LinearSVR(
                    max_iter=10000,
                    random_state=random_state
                ),
                "params": {
                    "model__C": [0.1, 1, 10],
                    "model__epsilon": [0.1, 1, 5]
                }
            }
        }

    elif task == "classification":
        return {
            "Logistic Regression": {
                "model": LogisticRegression(
                    max_iter=2000,
                    solver="liblinear",
                    random_state=random_state
                ),
                "params": {
                    "model__C": [0.01, 0.1, 1, 10],
                    "model__penalty": ["l1", "l2"],
                    "model__class_weight": [None, "balanced"]
                }
            },
            "LinearSVC": {
                "model": LinearSVC(
                    max_iter=10000,
                    random_state=random_state
                ),
                "params": {
                    "model__C": [0.01, 0.1, 1, 10],
                    "model__class_weight": [None, "balanced"]
                }
            }
        }

    else:
        raise ValueError("Invalid task.")