import pandas as pd



def r_forest(df1):
    df_r_forest = df1.drop(columns=["genres", "production_companies", "production_countries"])
    # ВОЗЬМЕМ ЗА ОСНОВУ ДАТАФРЕЙМ КОТОРЫЙ ИСПОЛЬЗОВАЛИ ДЛЯ ПРОШЛЫХ МОДЕЛЕЙ
    return df_r_forest