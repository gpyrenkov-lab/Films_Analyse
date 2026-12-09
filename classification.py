import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import GridSearchCV,RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from FEATURE_ENGINERING import feature_engineering_r_forest_new
import numpy as np
from sklearn.impute import SimpleImputer





def r_forest(df1):
    df_r_forest = df1.drop(columns=["genres", "production_companies", "production_countries"])
    # ВОЗЬМЕМ ЗА ОСНОВУ ДАТАФРЕЙМ КОТОРЫЙ ИСПОЛЬЗОВАЛИ ДЛЯ ПРОШЛЫХ МОДЕЛЕЙ
    return df_r_forest

def prepare_r_forest(df_r_forest):
        X_r_forest = df_r_forest[["runtime", "budget", "year", "only_genres", "company", "country"]]
        y_r_forest = df_r_forest["profitable"]
        X_train_r_f, X_test_r_f, y_train_r_f, y_test_r_f = train_test_split(X_r_forest, y_r_forest, random_state=42,
                                                                            test_size=0.2, stratify=y_r_forest)
        cat_r_f = X_r_forest.select_dtypes(include=["str"]).columns
        col_r_f = X_r_forest.select_dtypes(include=["number"]).columns
        # ОПРЕДЕЛИЛИ НАШИ КОЛИЧЕСТВЕННЫЕ И КАТЕГОРИАЛЬНЫЕ ПРИЗНАКИ
        pipeline_r_f = Pipeline([
            ("scaler", StandardScaler()),
            ("encoder", OneHotEncoder(sparse_output=False, handle_unknown="ignore", drop="first")),
        ])

        itog_preprocessing_r_f = ColumnTransformer([
            ("col", StandardScaler(), col_r_f),
            ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore", drop="first"), cat_r_f)
        ])
        X_train_r_f_final = itog_preprocessing_r_f.fit_transform(X_train_r_f)
        X_test_r_f_final = itog_preprocessing_r_f.transform(X_test_r_f)
        return X_train_r_f_final, X_test_r_f_final, y_train_r_f, y_test_r_f

def learning_r_forest(X_train_r_f_final,X_test_r_f_final,y_train_r_f, y_test_r_f):
    parametrs_grid = {
        "criterion": ["gini", "entropy"],
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_leaf": [1, 2],
        "min_samples_split": [2, 5]
    }

    model_r_f = RandomForestClassifier()
    grid_r_f = GridSearchCV(model_r_f, parametrs_grid, cv=4, scoring="f1", n_jobs=-1)
    grid_r_f.fit(X_train_r_f_final, y_train_r_f)
    best_model_grid = grid_r_f.best_estimator_
    predictions_r_f_grid = best_model_grid.predict(X_test_r_f_final)
    report_r_f_grid = classification_report(y_test_r_f, predictions_r_f_grid)
    # print(report_r_f_grid)
    # Можно сделать вывод: что используя только признаки которые домтупны до показа фильма("popularity" and "vote_average" эти признаки сипользовать нельзя посокльку может возникнуть DataLeakage)  модель достаточно плохо классифицирует оьекты
    # Следующим улучшением будет подбор параметров модели с помощью RandomizedSearchCV
    parametrs_rndm = {
        "criterion": ["gini", "entropy"],
        "n_estimators": [100, 200, 300, 400, 500],
        "max_depth": [None, 10, 20, 40, 50],
        "min_samples_leaf": [1, 2, 4, 8],
        "min_samples_split": [2, 5, 10, 20]}

    rndm_r_f = RandomizedSearchCV(model_r_f, parametrs_rndm, n_iter=20, cv=4, scoring="f1")
    rndm_r_f.fit(X_train_r_f_final, y_train_r_f)
    best_model_rndm = rndm_r_f.best_estimator_
    predictions_r_f_rndm = best_model_rndm.predict(X_test_r_f_final)
    return best_model_rndm,best_model_grid,predictions_r_f_grid,predictions_r_f_rndm

def prepare_r_forest_new(df_r_forest,df1,country_df,genres_df):
    df=feature_engineering_r_forest_new(df_r_forest,df1)
    X_r_forest_new = df[
        ["runtime", "budget", "year", "only_genres", "company", "country", "Budget_per_minute", "cnt_genres"]]
    y_r_forest_new = df["profitable"]

    cat_r_f_new = X_r_forest_new.select_dtypes(include=["str"]).columns
    col_r_f_new = X_r_forest_new.select_dtypes(include=["number"]).columns

    numeric_pipeline_new = Pipeline([
        ("imput", SimpleImputer(strategy="median")),
    ])
    categorial_pipeline_new = Pipeline([
        ("encoder", OneHotEncoder(sparse_output=False, handle_unknown="ignore", drop="first"))
    ])
    itog_preprocessing_r_f_new = ColumnTransformer([
        ("kol", numeric_pipeline_new, col_r_f_new),
        ("cat", categorial_pipeline_new, cat_r_f_new)
    ])

    X_train_r_f_new, X_test_r_f_new, y_train_r_f_new, y_test_r_f_new= train_test_split(X_r_forest_new, y_r_forest_new,
                                                                                random_state=42, test_size=0.2,
                                                                                stratify=y_r_forest_new)
    X_train_r_f_final_new = itog_preprocessing_r_f_new.fit_transform(X_train_r_f_new)
    X_test_r_f_final_new = itog_preprocessing_r_f_new.transform(X_test_r_f_new)
    all_names_RF = (["country_" + c for c in country_df.columns] + ["genre_s" + c for c in genres_df.columns] + list(
        itog_preprocessing_r_f_new.get_feature_names_out()))
    X_test_r_f_final_new = pd.DataFrame(np.concatenate(
        [country_df.loc[X_test_r_f_new.index, :, ], genres_df.loc[X_test_r_f_new.index, :, ], X_test_r_f_final_new],
        axis=1), columns=all_names_RF)
    X_train_r_f_final_new = pd.DataFrame(np.concatenate(
        [country_df.loc[X_train_r_f_new.index, :, ], genres_df.loc[X_train_r_f_new.index, :, ], X_train_r_f_final_new],
        axis=1), columns=all_names_RF)
    return X_train_r_f_final_new,X_test_r_f_final_new,y_train_r_f_new, y_test_r_f_new


def learning_r_forest_new(X_train_r_f_final_new,X_test_r_f_final_new,y_train_r_f_new, y_test_r_f_new):
    parametrs_grid = {
        "criterion": ["gini", "entropy"],
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_leaf": [1, 2],
        "min_samples_split": [2, 5]
    }
    def train_model_RF(X_train, X_test, y_train, y_test):
        grid = GridSearchCV(RandomForestClassifier(), parametrs_grid, cv=4, scoring="f1", n_jobs=-1)
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_
        predictions = best_model.predict(X_test)
        report = classification_report(y_test, predictions)
        return best_model, predictions, report

    (best_model_new, predictions_r_f_new,
     report_r_f_new) = train_model_RF(X_train_r_f_final_new, X_test_r_f_final_new, y_train_r_f_new, y_test_r_f_new)
    return best_model_new, predictions_r_f_new, report_r_f_new



