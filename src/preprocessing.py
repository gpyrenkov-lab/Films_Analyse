import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
import json
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from .credits import prepare_credits


def prepare_data():
    df=pd.read_csv("data/tmdb_5000_movies.csv")
    movies=df.copy()
    movies=movies.drop(columns=["tagline", "homepage", "overview"])
    movies["genres"]=movies["genres"].apply(json.loads)
    movies["release_date"]=pd.to_datetime(movies["release_date"])
    movies["year"]=movies["release_date"].dt.year


# Новый признак: все жанры коннркетного фильма
    movies["all_genres"]=movies["genres"].apply(lambda x: [i["name"] for i in x])
# Создаем отдельный бинарный преобразователь для стран и жанров, поскольку для каждого обьекта содержится список из этих признаков.
    work=MultiLabelBinarizer()
    genres_encoded=work.fit_transform(movies["all_genres"])
    genres_df=pd.DataFrame(
    genres_encoded,
    columns=work.classes_,
    index=movies.index)



    film_genres=[]
    for film in movies["genres"]:
        if len(film)>0:
            film_genres.append(film[0]["name"])
        else:film_genres.append("Unknown")

    movies["only_genres"]=film_genres
# Новый признак: только первый жанр каждого фильма!

    company=[]
    movies["production_companies"]=movies["production_companies"].apply(json.loads)
    for film in movies["production_companies"]:
        if len(film)>0:
            company.append(film[0]["name"])
        else:company.append("Not a Company")
    movies["company"]=company
    company_counts=movies["company"].value_counts()
    movies.loc[movies["company"].isin(company_counts[company_counts<=10].index),"company"]="Not_popular"

    movies["production_countries"]=movies["production_countries"].apply(json.loads)
    countries=[]
    for country in movies["production_countries"]:
        if len(country)>0:
            countries.append(country[0]["iso_3166_1"])
        else:countries.append("Unknown")
    movies["country"]=countries

# Новый признак: все страны производства конкретного фильма
    work=MultiLabelBinarizer()
    movies["all_countries"]=movies["production_countries"].apply(lambda x:[i["iso_3166_1"] for i in x])
    country_encoded=work.fit_transform(movies["all_countries"])
    country_df=pd.DataFrame(
    country_encoded,
    columns=work.classes_,
    index=movies.index)
    movies.loc[movies["country"].isin(movies["country"].value_counts()[movies["country"].value_counts()<=10].index),"country"]="Unknown"
    credits,names_directors=prepare_credits()
    movies=movies.merge(credits,left_on="id",right_on="movie_id",how="left")

    return movies,genres_df,country_df,names_directors
# ЗАКОНЧИЛИ ПЕРВИЧНЫЙ ОСМОТР И ОБРАБОТКУ ДАННЫХ







