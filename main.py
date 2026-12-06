import pandas as pd
from pyexpat import features
from sklearn.ensemble import RandomForestClassifier
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder,StandardScaler,MultiLabelBinarizer
from sklearn.model_selection import train_test_split,GridSearchCV,RandomizedSearchCV
from sklearn.metrics import classification_report,mean_squared_error,r2_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import json

df=pd.read_csv("data/tmdb_5000_movies.csv")
df1=df.copy()

df1=df1.drop(columns=["tagline", "homepage", "overview"])
print(df1.head(3))
print(df1.isna().sum())
print(df1.info())
print(df1.describe())
print(df1.columns)

imputer=SimpleImputer(strategy="most_frequent")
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
df1["all_countries"]=df1["production_countries"].apply(lambda x:[i["iso_3166_1"] for i in x])
country_encoded=work.fit_transform(df1["all_countries"])
country_df=pd.DataFrame(
    country_encoded,
    columns=work.classes_,
    index=df1.index)
df1.loc[df1["country"].isin(df1["country"].value_counts()[df1["country"].value_counts()<=10].index),"country"]="Unknown"
# ЗАКОНЧИЛИ ПЕРВИЧНЫЙ ОСМОТР И ОБРАБОТКУ ДАННЫХ

# ----------------------------------
# НАЧИНАЕМ ПРОВЕРКУ РАЛИЧНЫЙ ГИПОТЕЗ
#
# # 2. ТЕПЕРЬ УЗНАЕМ НАСКОЛЬКО СИЛЬНО СВЗАН РЕЙТИНГ С БЮДЖЕТОМ ФИЛЬМА

plt.figure(figsize=(10,5))
plt.scatter(
    df1["vote_average"],
    df1["budget"]
)
plt.xlabel("Vote_Average")
plt.ylabel("Budget")
plt.title("Vote_Average VS  Budget")
# plt.show()
# Очень интересный график.Видно что бюджет фильма очень плохо линейно связан с рейтингом фильма.
# Большинство фильмов расположены в диапазоне рейтинга  от 4.5 до 8



# # 3. ТЕПЕРЬ УЗНАЕМ НАСКОЛЬКО СИЛЬНО ЗАВИСИТ КОЛ-ВО ЛЮДЕЙ,ГОЛОСОВАВШИХ НА РЕЙТИНГ ФИЛЬМА
plt.figure(figsize=(10,5))
plt.scatter(
    df1["vote_count"],
    df1["budget"]
)
plt.xlabel("vote_count")
plt.ylabel("budget")
plt.title("vote_count VS  budget")
# plt.show()
# Здесь по графику можно заметить что связь линейная между этими 2-мя признаками слабая.Большинство значений
# 2000 голосовавших

# 4.Посмотрим насколько сильно связаны бюджет фильма от его года выхода
plt.figure(figsize=(10,5))
plt.scatter(
    df1["year"],
    df1["budget"]
)
plt.xlabel("year")
plt.ylabel("budget")
plt.title("YEAR_VS_BUDGET")
# plt.show()
# На этом графике отчетливо видно насколько сильно возрос бюджет фильмов в 21 веке по сравнению с 20


# ПЕРЕХОДИМ К ОБУЧЕНИЮ  МОДЕЛЕЙ ДЛЯ РАЗЛИЧНЫХ ЗАДАЧ
# 1.1 СПЕРВА ОБУЧИМ МНОЖЕСТВЕННУЮ ЛИНЕЙНУЮ РЕГРЕССИЮ
# ПЫТАЕМСЯ ПРЕДСКАЗАТЬ РЕЙТИНГ ФИЛЬМА ИСПОЛЬЗУЯ САМЫЕ ОСНОВНЫЕ КОЛИЧЕСТВЕННЫЕ ПРИЗНАКИ
X_linear_regression1=df1[["runtime", "budget", "revenue", "popularity", "year"]]
y=df1["vote_average"]
linear_model1=LinearRegression()
X_train_lr1,X_test_lr1,y_train_lr1,y_test_lr1=train_test_split(X_linear_regression1,y,random_state=42)
X_train_lr1_imputer=imputer.fit_transform(X_train_lr1)
X_test_lr1_imputer=imputer.transform(X_test_lr1)


linear_model1.fit(X_train_lr1_imputer, y_train_lr1)
predictions_lr1=linear_model1.predict(X_test_lr1_imputer)
predictions_lr1_train=linear_model1.predict(X_train_lr1_imputer)
MSE_test_lr1=mean_squared_error(y_test_lr1, predictions_lr1)
MSE_train_lr1=mean_squared_error(y_train_lr1, predictions_lr1_train)
R2_lr1=(linear_model1.score(X_test_lr1_imputer,y_test_lr1 ))
print(f"R2:{R2_lr1}")

residuals_abs_linear_model=abs(y_test_lr1 - predictions_lr1)
print(f"MSE_train_lr1:{MSE_train_lr1}")
print(f"MSE_test_lr1:{MSE_test_lr1}")
# из результатов предсказний можно понять что линейная регрессия, используя данные признаки довольно плохо выполняет свою задачу
df_for_linear_model=pd.DataFrame({"predictions":predictions_lr1.round(2), "residuals":residuals_abs_linear_model.round(2), "real_target":y_test_lr1, "year":df1.loc[y_test_lr1.index, "year"]})
# print(df_for_linear_model)
# получили таблицу для более удобной визуализации ошибок модели
plt.figure(figsize=(10,5))
plt.scatter(
    df_for_linear_model["real_target"],
    df_for_linear_model["residuals"]
)
plt.title("RESIDUALS_vs_TARGET")
plt.xlabel("real_target")
plt.ylabel("residuals")
plt.show()
# данный график нам показывает при каких реальных значениях рейтинга модель  совершает наиболее значительные ошибки!

plt.figure(figsize=(10,5))
plt.bar(
    df_for_linear_model["year"],
    df_for_linear_model["residuals"])
plt.xlabel("year")
plt.ylabel("residuals")
plt.title("RESIDUALS_DECADE")
# plt.show()
# # Здесь мы определили в каких десятилетях модель совершала наибольшие ошибки
# # Вывод наша модель довольно плохо предсказывает рейтинг и основной причиной этому служит именно нехватка признаков
# # -----------------------
# # 1.2 Добавим в нашу модель дополнительные категориальные признаки(преобразовав их в бинарные) и посмотрим как измениться качество нашей модели
#
#
cat=["only_genres","company","country"]
kol=X_linear_regression1.columns
# print(kol)
#
#
# print(f"Жанров:{df1["only_genres"].nunique()}")
# print(f"Компаний:{df1["company"].nunique()}")
# print(f"Стран:{df1["country"].nunique()}")
#
# print(df1.columns)

# Для жанра ситуация схожа с признаков "decade" следовательно также используем OneHotEncoder

X_linear_regression2=df1[["year","country","runtime","budget","revenue","popularity","only_genres","company"]]
y=df1["vote_average"]
X_train_lr2,X_test_lr2,y_train_lr2,y_test_lr2=train_test_split(X_linear_regression2,y,random_state=42)
X_train_numeric_lr2=X_train_lr2.drop(columns=["only_genres","country","company"])
X_test_numeric_lr2=X_test_lr2.drop(columns=["only_genres","country","company"])
X_train_numeric_lr2_imputer=imputer.fit_transform(X_train_numeric_lr2)
X_test_numeric_lr2_imputer=imputer.transform(X_test_numeric_lr2)





encoder=OneHotEncoder(drop="first",sparse_output=False,handle_unknown="ignore")
X_encoded_train_lr_2=(encoder.fit_transform(X_train_lr2[["only_genres","country","company"]]))
X_encoded_test_lr_2=(encoder.transform(X_test_lr2[["only_genres","country","company"]]))

X_train_lr2_final=np.concatenate([X_encoded_train_lr_2,X_train_numeric_lr2_imputer],axis=1)
X_test_lr2_final=np.concatenate([X_encoded_test_lr_2,X_test_numeric_lr2_imputer],axis=1)

model_lr2=LinearRegression()
model_lr2.fit(X_train_lr2_final,y_train_lr2)
predictions_lr2=model_lr2.predict(X_test_lr2_final)
R2_lr2=r2_score(y_test_lr2,predictions_lr2)
# print(f"R2_lr2:{R2_lr2} ")
MSE_lr2=mean_squared_error(y_test_lr2,predictions_lr2)
# print(f"MSE1:{MSE_test_lr1}")
# print(f"MSE2:{MSE_lr2}")
# print(f"R2_lr1:{R2_lr1}")
#R2_lr2:0.049534553406561654
# MSE1:1.4199816618930083
# MSE2:1.4199816618930081
# R2_lr1:0.04953455340656154
# По результатм качетсва 2-х моделей можно сделать предположение что предсказывать рейтинг фильма благодаря линейной регрессии очень плохая идея
# поскольку закономерности могут быть вообще не линейными





print("----------------------------------------------------")
# ТЕПЕРЬ ПЕРЕХОДИМ К ЗАДАЧАМ КЛАССИФИКАЦИИ
# СОЗДАДИМ ЦЕЛЕВУЮ ПЕРЕМЕННУЮ - "ОКУПИЛСЯ ЛИ ФИЛЬМ?"
# Пытаемся отнести фильм к классу окупится или нет, еще до показа самого фильма.

df_r_forest=df1.drop(columns=["genres","production_companies","production_countries"])
# ВОЗЬМЕМ ЗА ОСНОВУ ДАТАФРЕЙМ КОТОРЫЙ ИСПОЛЬЗОВАЛИ ДЛЯ ПРОШЛЫХ МОДЕЛЕЙ

df_r_forest["profitable"]=(df_r_forest["revenue"]>df_r_forest["budget"]).astype(int)
print(df_r_forest["profitable"].value_counts())
# Можно заметить что сильного дисбаланса классов не прослеживается:
# 1    2585
# 0    2218
print(df_r_forest.columns)
X_r_forest=df_r_forest[["runtime","budget","year","only_genres","company","country"]]
y_r_forest=df_r_forest["profitable"]
X_train_r_f,X_test_r_f,y_train_r_f,y_test_r_f=train_test_split(X_r_forest,y_r_forest,random_state=42,test_size=0.2,stratify=y_r_forest)
cat_r_f=X_r_forest.select_dtypes(include=["str"]).columns
col_r_f=X_r_forest.select_dtypes(include=["number"]).columns
# ОПРЕДЕЛИЛИ НАШИ КОЛИЧЕСТВЕННЫЕ И КАТЕГОРИАЛЬНЫЕ ПРИЗНАКИ

pipeline_r_f=Pipeline([
    ("scaler",StandardScaler()),
    ("encoder",OneHotEncoder(sparse_output=False,handle_unknown="ignore",drop="first")),
])

itog_preprocessing_r_f=ColumnTransformer([
    ("col",StandardScaler(),col_r_f),
    ("cat",OneHotEncoder(sparse_output=False,handle_unknown="ignore",drop="first"),cat_r_f)
])
X_train_r_f_final=itog_preprocessing_r_f.fit_transform(X_train_r_f)
X_test_r_f_final=itog_preprocessing_r_f.transform(X_test_r_f)
parametrs_grid={
    "criterion":["gini","entropy"],
    "n_estimators":[100,200],
    "max_depth":[None,10,20],
    "min_samples_leaf":[1,2],
    "min_samples_split":[2,5]
}


model_r_f=RandomForestClassifier()
grid_r_f=GridSearchCV(model_r_f, parametrs_grid, cv=4, scoring="f1", n_jobs=-1)
grid_r_f.fit(X_train_r_f_final,y_train_r_f)
best_model_grid=grid_r_f.best_estimator_
predictions_r_f_grid=best_model_grid.predict(X_test_r_f_final)
report_r_f_grid=classification_report(y_test_r_f, predictions_r_f_grid)
# print(report_r_f_grid)
# Можно сделать вывод: что используя только признаки которые домтупны до показа фильма("popularity" and "vote_average" эти признаки сипользовать нельзя посокльку может возникнуть DataLeakage)  модель достаточно плохо классифицирует оьекты
# Следующим улучшением будет подбор параметров модели с помощью RandomizedSearchCV
parametrs_rndm={
    "criterion":["gini","entropy"],
    "n_estimators":[100,200,300,400,500],
    "max_depth":[None,10,20,40,50],
    "min_samples_leaf":[1,2,4,8],
    "min_samples_split":[2,5,10,20]}


rndm=RandomizedSearchCV(model_r_f,parametrs_rndm,n_iter=20,cv=4,scoring="f1")
rndm.fit(X_train_r_f_final,y_train_r_f)
best_model_rndm=rndm.best_estimator_
predictions_r_f_rndm=best_model_rndm.predict(X_test_r_f_final)
report_r_f_rndm=classification_report(y_test_r_f,predictions_r_f_rndm)
# print(report_r_f_rndm)
# print(grid_r_f.best_params_)
# print(rndm.best_params_)
# МОЖНО ЗАМЕТИТЬ ЧТО С ИЗМЕНЕНИЕМ С GridSearchCV на RandomizedSearchCV В ЦЕЛОМ НЕ УЛУЧШИЛО КАЧЕСТВО МОДЕЛИ
# ЛУЧШИЕ ПАРАМЕТРЫ КАЖДОГО МЕТОДА ПОДБОРА ГИПЕРПАРАМЕТРОВ:
# GridSearchCV: {'criterion': 'entropy', 'max_depth': 10, 'min_samples_leaf': 2, 'min_samples_split': 5, 'n_estimators': 100}
# RandomizedSearchCV: {'n_estimators': 100, 'min_samples_split': 5, 'min_samples_leaf': 2, 'max_depth': 10, 'criterion': 'gini'}

# FEATURE ENGINEERING


df_r_forest["runtime"]=df_r_forest["runtime"].replace(0,np.nan)
# Новый признак: стоимость минуты фильма!
df_r_forest["Budget_per_minute"]=(df_r_forest["budget"]/df_r_forest["runtime"])
# Новый признак: кол-во жанров для каждого фильма.
df_r_forest["cnt_genres"]=df1["genres"].apply(len)
X_r_forest_new=df_r_forest[["runtime","budget","year","only_genres","company","country","Budget_per_minute","cnt_genres"]]
y_r_forest=df_r_forest["profitable"]

print(X_r_forest_new.isna().sum())
cat_r_f_new=X_r_forest_new.select_dtypes(include=["str"]).columns
col_r_f_new=X_r_forest_new.select_dtypes(include=["number"]).columns

numeric_pipeline_new=Pipeline([
    ("imput",SimpleImputer(strategy="median")),
])
categorial_pipeline_new=Pipeline([
    ("encoder",OneHotEncoder(sparse_output=False,handle_unknown="ignore",drop="first"))
])
itog_preprocessing_r_f_new=ColumnTransformer([
    ("kol",numeric_pipeline_new,col_r_f_new),
    ("cat",categorial_pipeline_new,cat_r_f_new)
])
X_train_r_f_new,X_test_r_f_new,y_train_r_f,y_test_r_f=train_test_split(X_r_forest_new,y_r_forest,random_state=42,test_size=0.2,stratify=y_r_forest)
X_train_r_f_final_new=itog_preprocessing_r_f_new.fit_transform(X_train_r_f_new)
X_train_r_f_final_new=pd.DataFrame(np.concatenate([country_df.loc[X_train_r_f_new.index,:,],genres_df.loc[X_train_r_f_new.index,:,],X_train_r_f_final_new],axis=1))
X_test_r_f_final_new=itog_preprocessing_r_f_new.transform(X_test_r_f_new)
X_test_r_f_final_new=pd.DataFrame(np.concatenate([genres_df.loc[X_test_r_f_new.index,:,],country_df.loc[X_test_r_f_new.index,:,],X_test_r_f_final_new],axis=1))

def train_model(X_train,X_test,y_train,y_test):
    grid=GridSearchCV(RandomForestClassifier(),parametrs_grid,cv=4,scoring="f1",n_jobs=-1)
    grid.fit(X_train,y_train)
    best_model=grid.best_estimator_
    predictions=best_model.predict(X_test)
    report=classification_report(y_test,predictions)
    return best_model,predictions,report

(best_model_new,predictions_r_f_new,
 report_r_f_new)=train_model(X_train_r_f_final_new,X_test_r_f_final_new,y_train_r_f,y_test_r_f)

print(f"FEAT.ENGIN:{report_r_f_new}")
print(f"NORMAL:{report_r_f_grid}")


feature_importance=pd.DataFrame({
    "feature":X_train_r_f_final_new.columns,
    "importnace":best_model_new.feature_importances_
})
feature_importance=feature_importance.sort_values(by="importnace",ascending=False)

print(feature_importance)
