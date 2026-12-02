"""The five classifiers, each wrapped in a scale -> SMOTE -> model pipeline.

The imbalanced-learn Pipeline applies SMOTE only while fitting. When the
pipeline predicts on a test fold, the SMOTE step is skipped, so synthetic
samples never reach the test data.
"""

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

MODEL_NAMES = ["Random Forest", "XGBoost", "Logistic Regression", "SVM (linear)", "Naive Bayes"]


def make_classifier(name: str, seed: int):
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=seed)
    if name == "XGBoost":
        return XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.1, subsample=0.8,
            colsample_bytree=0.8, n_jobs=-1, random_state=seed)
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=2000)
    if name == "SVM (linear)":
        # A kernel SVM would take hours over 250 fits on ~25k rows; the linear
        # SVM trains in about a second. ROC-AUC uses its decision function.
        return LinearSVC(C=1.0, max_iter=5000, random_state=seed)
    if name == "Naive Bayes":
        return GaussianNB()
    raise ValueError(f"unknown model: {name}")


def make_pipeline(name: str, seed: int, smote: bool = True) -> Pipeline:
    steps = [("scale", StandardScaler())]
    if smote:
        steps.append(("smote", SMOTE(random_state=seed)))
    steps.append(("model", make_classifier(name, seed)))
    return Pipeline(steps)
