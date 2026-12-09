import pandas as pd
import numpy as np



def feature_engineering_df1(df1):
    df1=df1.copy()
    # Новые признаки:
    # Квадратичные признаки
    df1["square_budget"] = df1["budget"] ** 2
    # Логарифмированные признаки:
    df1["log_budget"] = np.log1p(df1["budget"])
    return df1


def feature_engineering_r_forest(df_r_forest):
    df_r_forest=df_r_forest.copy()
    # СОЗДАДИМ ЦЕЛЕВУЮ ПЕРЕМЕННУЮ - "ОКУПИЛСЯ ЛИ ФИЛЬМ?"
    df_r_forest["profitable"]=(df_r_forest["revenue"]>df_r_forest["budget"]).astype(int)
    return df_r_forest