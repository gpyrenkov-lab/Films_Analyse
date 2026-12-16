import pandas as pd
from sklearn.dummy import DummyClassifier,DummyRegressor
from sklearn.metrics import ( accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score)

def evaluate_classifier(model,X_test,y_test):
    predictions=model.predict(X_test)
    predictions_proba=model.predict_proba(X_test)[:,1]

    return {
        "Accuracy":accuracy_score(y_test,predictions),
        "Precision":precision_score(y_test,predictions),
        "Recall":recall_score(y_test,predictions),
        "F1":f1_score(y_test,predictions)
    }

def dummy_classifier(X_train,y_train,X_test,y_test):
    model=DummyClassifier(strategy="most_frequent")
    model.fit(X_train,y_train)

    res= evaluate_classifier(model,X_test,y_test)
    return res
