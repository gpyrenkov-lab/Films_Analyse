import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from .feature_engineering import feature_engineering_r_forest_new
from sklearn.metrics import roc_auc_score,f1_score,accuracy_score
from sklearn.feature_selection import RFE
import numpy as np

from sklearn.impute import SimpleImputer





def r_forest(movies):
    df_r_forest = movies.drop(columns=["genres", "production_companies", "production_countries"])
    # ВОЗЬМЕМ ЗА ОСНОВУ ДАТАФРЕЙМ КОТОРЫЙ ИСПОЛЬЗОВАЛИ ДЛЯ ПРОШЛЫХ МОДЕЛЕЙ
    return df_r_forest

def prepare_r_forest(df_r_forest,names_directors):
        X_r_forest = df_r_forest[["runtime", "budget", "year", "only_genres", "company", "country","cnt_actors","cnt_crew","cnt_male_actors","cnt_female_actors"]+names_directors]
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

        return X_train_r_f, X_test_r_f, y_train_r_f, y_test_r_f,itog_preprocessing_r_f

def learning_r_forest(X_train_r_f, X_test_r_f, y_train_r_f, y_test_r_f, itog_preprocessing_r_f):
    parametrs_grid = {
        "model__criterion": ["gini", "entropy"],
        "model__n_estimators": [100, 200],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_leaf": [1, 2],
        "model__min_samples_split": [2, 5]
    }
    pipeline=Pipeline([
        ("itog_preprocessing_r_f",itog_preprocessing_r_f),
        ("model",RandomForestClassifier())
    ])


    grid_r_f = GridSearchCV(pipeline, parametrs_grid, cv=4, scoring="precision", n_jobs=-1)
    grid_r_f.fit(X_train_r_f, y_train_r_f)
    best_model_grid = grid_r_f.best_estimator_
    predictions_r_f_grid_test = best_model_grid.predict(X_test_r_f)
    predictions_r_f_grid_train = best_model_grid.predict(X_train_r_f)

    # Создаю датафрейм для удебоного сравнения предсказаний модели на train and test
    accuracy_train_rf_grid=accuracy_score(y_train_r_f,predictions_r_f_grid_train)
    accuracy_test_rf_grid = accuracy_score(y_test_r_f, predictions_r_f_grid_test)
    f1_train_rf_grid = f1_score(y_train_r_f, predictions_r_f_grid_train)
    f1_test_rf_grid = f1_score(y_test_r_f, predictions_r_f_grid_test)
    roc_auc_train_rf_grid = roc_auc_score(y_train_r_f, predictions_r_f_grid_train)
    roc_auc_test_rf_grid = roc_auc_score(y_test_r_f, predictions_r_f_grid_test)
    compare_train_test_gr=pd.DataFrame({
        "accuracy_train":[accuracy_train_rf_grid],
        "accuracy_test":[accuracy_test_rf_grid],
        "f1_train":[f1_train_rf_grid],
        "f1_test":[f1_test_rf_grid],
        "roc_auc_train":[roc_auc_train_rf_grid],
        "roc_auc_test":[roc_auc_test_rf_grid]
    })


    # Можно сделать вывод: что используя только признаки которые домтупны до показа фильма("popularity" and "vote_average" эти признаки сипользовать нельзя посокльку может возникнуть DataLeakage)  модель достаточно плохо классифицирует оьекты
    # Следующим улучшением будет подбор параметров модели с помощью RandomizedSearchCV
    parametrs_rndm = {
        "model__criterion": ["gini", "entropy"],
        "model__n_estimators": [100, 200, 300, 400, 500],
        "model__max_depth": [None, 10, 20, 40, 50],
        "model__min_samples_leaf": [1, 2, 4, 8],
        "model__min_samples_split": [2, 5, 10, 20]}

    rndm_r_f = RandomizedSearchCV(pipeline, parametrs_rndm, n_iter=20, cv=4, scoring="precision")
    rndm_r_f.fit(X_train_r_f, y_train_r_f)
    best_model_rndm = rndm_r_f.best_estimator_
    predictions_r_f_rndm_test = best_model_rndm.predict(X_test_r_f)
    predictions_r_f_rndm_train = best_model_rndm.predict(X_train_r_f)
    return best_model_rndm,best_model_grid,predictions_r_f_grid_test,predictions_r_f_rndm_test,grid_r_f,rndm_r_f,compare_train_test_gr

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
    pipeline=Pipeline([
        ("rfe",RFE(RandomForestClassifier(),step=7)),
        ("main_model",RandomForestClassifier(random_state=42))
    ])
    parametrs_grid = {
        "main_model__criterion": ["gini", "entropy"],
        "main_model__n_estimators": [100, 200],
        "main_model__max_depth": [3,5,8,10],
        "main_model__min_samples_leaf": [1, 2],
        "main_model__min_samples_split": [2, 5],
        "rfe__n_features_to_select":[5,8,10]
    }
    def train_model_RF(X_train, X_test, y_train, y_test):
        grid = GridSearchCV(pipeline, parametrs_grid, cv=4, scoring="f1", n_jobs=-1)
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_
        predictions = best_model.predict(X_test)
        report = classification_report(y_test, predictions)
        return best_model, predictions, report

    (best_model_new, predictions_r_f_new,
     report_r_f_new) = train_model_RF(X_train_r_f_final_new, X_test_r_f_final_new, y_train_r_f_new, y_test_r_f_new)
    return best_model_new, predictions_r_f_new, report_r_f_new



