import pandas as pd
import numpy as np



def feature_engineering_df1(movies):
    movies=movies.copy()
    # Новые признаки:
    # Квадратичные признаки
    movies["square_budget"] = movies["budget"] ** 2
    # Логарифмированные признаки:
    movies["log_budget"] = np.log1p(movies["budget"])
    return movies


def feature_engineering_r_forest(df_r_forest):
    df_r_forest=df_r_forest.copy()
    valid_films=(df_r_forest["revenue"]>0)&(df_r_forest["budget"]>0)
    df_r_forest=df_r_forest.loc[valid_films].copy()
    # СОЗДАДИМ ЦЕЛЕВУЮ ПЕРЕМЕННУЮ - "ОКУПИЛСЯ ЛИ ФИЛЬМ?"
    df_r_forest["profitable"]=(df_r_forest["revenue"]>df_r_forest["budget"]).astype(int)
    return df_r_forest


def feature_engineering_r_forest_new(df_r_forest,df1):
    df_r_forest_new=df_r_forest.copy()
    df_r_forest_new["runtime"]=df_r_forest["runtime"].replace(0,np.nan)
    # Новый признак: стоимость минуты фильма!
    df_r_forest_new["Budget_per_minute"]=(df_r_forest_new["budget"]/df_r_forest_new["runtime"])


    # Новый признак: кол-во жанров для каждого фильма.
    df_r_forest_new["cnt_genres"]=df1["genres"].apply(len)
    return df_r_forest_new