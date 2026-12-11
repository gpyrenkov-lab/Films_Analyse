import pandas as pd
import json
from sklearn.preprocessing import MultiLabelBinarizer
import numpy as np

def prepare_credits():
    df=pd.read_csv("data/tmdb_5000_credits.csv")

    df["cast"]=df["cast"].apply(json.loads)
    df["crew"]=df["crew"].apply(json.loads)
    df["cnt_actors"]=df["cast"].apply(len)
    df["director"]=df["crew"].apply(lambda x:[i["name"] for i in x if i["job"]=="Director"])
    df["cnt_crew"]=df["crew"].apply(len)
    df["cnt_male_actors"]=df["cast"].apply(lambda x:len([i["name"] for i in x if i["gender"]==2]))
    df["cnt_female_actors"]=df["cast"].apply(lambda x:len([i["name"] for i in x if i["gender"]==1]))

    director_counts=df["director"].explode().value_counts()
    popular_directors=director_counts[director_counts>5].index
    df["popular_directors"]=df["director"].apply(lambda names:[name for name in names if name in popular_directors ])

    work_cr=MultiLabelBinarizer()
    pop_directors=work_cr.fit_transform(df["popular_directors"])
    new_directors=pd.DataFrame(
    pop_directors,
    columns=work_cr.classes_,
    index=df.index)


    features_without_director=pd.DataFrame({
    "movie_id":df["movie_id"],
    "cnt_actors":df["cnt_actors"],
    "cnt_crew":df["cnt_crew"],
    "cnt_male_actors":df["cnt_male_actors"],
    "cnt_female_actors":df["cnt_female_actors"]
    }   )

# all_names_cr=([features_without_director.columns]+[new_directors.columns])


    credits=pd.concat([features_without_director,new_directors],axis=1)
    return credits,new_directors.columns.tolist()
