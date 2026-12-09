import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
import json
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
def prepare_data():
    df=pd.read_csv("data/tmdb_5000_movies.csv")
    df1=df.copy()
    df1=df1.drop(columns=["tagline", "homepage", "overview"])
    df1["genres"]=df1["genres"].apply(json.loads)
    df1["release_date"]=pd.to_datetime(df1["release_date"])
    df1["year"]=df1["release_date"].dt.year


# Новый признак: все жанры коннркетного фильма
    df1["all_genres"]=df1["genres"].apply(lambda x: [i["name"] for i in x])
# Создаем отдельный бинарный преобразователь для стран и жанров, поскольку для каждого обьекта содержится список из этих признаков.
    work=MultiLabelBinarizer()
    genres_encoded=work.fit_transform(df1["all_genres"])
    genres_df=pd.DataFrame(
    genres_encoded,
    columns=work.classes_,
    index=df1.index)



    film_genres=[]
    for film in df1["genres"]:
        if len(film)>0:
            film_genres.append(film[0]["name"])
        else:film_genres.append("Unknown")

    df1["only_genres"]=film_genres
# Новый признак: только первый жанр каждого фильма!

    company=[]
    df1["production_companies"]=df1["production_companies"].apply(json.loads)
    for film in df1["production_companies"]:
        if len(film)>0:
            company.append(film[0]["name"])
        else:company.append("Not a Company")
    df1["company"]=company
    company_counts=df1["company"].value_counts()
    df1.loc[df1["company"].isin(company_counts[company_counts<=10].index),"company"]="Not_popular"

    df1["production_countries"]=df1["production_countries"].apply(json.loads)
    countries=[]
    for country in df1["production_countries"]:
        if len(country)>0:
            countries.append(country[0]["iso_3166_1"])
        else:countries.append("Unknown")
    df1["country"]=countries

# Новый признак: все страны производства конкретного фильма
    work=MultiLabelBinarizer()
    df1["all_countries"]=df1["production_countries"].apply(lambda x:[i["iso_3166_1"] for i in x])
    country_encoded=work.fit_transform(df1["all_countries"])
    country_df=pd.DataFrame(
    country_encoded,
    columns=work.classes_,
    index=df1.index)
    df1.loc[df1["country"].isin(df1["country"].value_counts()[df1["country"].value_counts()<=10].index),"country"]="Unknown"

    return df1,genres_df,country_df
# ЗАКОНЧИЛИ ПЕРВИЧНЫЙ ОСМОТР И ОБРАБОТКУ ДАННЫХ




