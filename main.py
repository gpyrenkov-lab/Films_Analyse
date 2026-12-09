import pandas as pd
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
from preprocessing import prepare_data
from regression import linear_regression1,linear_regression2,regression_compare
from FEATURE_ENGINERING import feature_engineering_r_forest,feature_engineering_df1


df1,genres_df,country_df=prepare_data()
df1=feature_engineering_df1(df1)

print(df1.head(3))
print(df1.isna().sum())
print(df1.info())
print(df1.describe())
print(df1.columns)


linear_model1,predictions_lr1,MSE_test_lr1,R2_lr1,df_for_linear_model=linear_regression1(df1)

# ----------------------------------
# НАЧИНАЕМ ПРОВЕРКУ РАЛИЧНЫЙ ГИПОТЕЗ
#
# # 2. ТЕПЕРЬ УЗНАЕМ НАСКОЛЬКО СИЛЬНО СВЗАН РЕЙТИНГ С БЮДЖЕТОМ ФИЛЬМА
#
# plt.figure(figsize=(10,5))
# plt.scatter(
#     df1["vote_average"],
#     df1["budget"]
# )
# plt.xlabel("Vote_Average")
# plt.ylabel("Budget")
# plt.title("Vote_Average VS  Budget")
# plt.show()
# Очень интересный график.Видно что бюджет фильма очень плохо линейно связан с рейтингом фильма.
# Большинство фильмов расположены в диапазоне рейтинга  от 4.5 до 8



# # 3. ТЕПЕРЬ УЗНАЕМ НАСКОЛЬКО СИЛЬНО ЗАВИСИТ КОЛ-ВО ЛЮДЕЙ,ГОЛОСОВАВШИХ НА РЕЙТИНГ ФИЛЬМА
# plt.figure(figsize=(10,5))
# plt.scatter(
#     df1["vote_count"],
#     df1["budget"]
# )
# plt.xlabel("vote_count")
# plt.ylabel("budget")
# plt.title("vote_count VS  budget")
# plt.show()
# Здесь по графику можно заметить что связь линейная между этими 2-мя признаками слабая.Большинство значений
# 2000 голосовавших

# 4.Посмотрим насколько сильно связаны бюджет фильма от его года выхода
# plt.figure(figsize=(10,5))
# plt.scatter(
#     df1["year"],
#     df1["budget"]
# )
# plt.xlabel("year")
# plt.ylabel("budget")
# plt.title("YEAR_VS_BUDGET")
# plt.show()
# На этом графике отчетливо видно насколько сильно возрос бюджет фильмов в 21 веке по сравнению с 20


# ПЕРЕХОДИМ К ОБУЧЕНИЮ  МОДЕЛЕЙ ДЛЯ РАЗЛИЧНЫХ ЗАДАЧ
# 1.1 СПЕРВА ОБУЧИМ МНОЖЕСТВЕННУЮ ЛИНЕЙНУЮ РЕГРЕССИЮ
# ПЫТАЕМСЯ ПРЕДСКАЗАТЬ РЕЙТИНГ ФИЛЬМА ИСПОЛЬЗУЯ САМЫЕ ОСНОВНЫЕ КОЛИЧЕСТВЕННЫЕ ПРИЗНАКИ
# Новые признаки:
# Квадратичные признаки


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



model_lr2,predictions_lr2,MSE_lr2,R2_lr2=linear_regression2(df1)
regression_compare(MSE_test_lr1,MSE_lr2,R2_lr1,R2_lr2)





print(f"Жанров:{df1["only_genres"].nunique()}")
print(f"Компаний:{df1["company"].nunique()}")
print(f"Стран:{df1["country"].nunique()}")







print("----------------------------------------------------")
# ТЕПЕРЬ ПЕРЕХОДИМ К ЗАДАЧАМ КЛАССИФИКАЦИИ

# Пытаемся отнести фильм к классу окупится или нет, еще до показа самого фильма.
df_r_forest=feature_engineering_r_forest(df1)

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
X_test_r_f_final_new=itog_preprocessing_r_f_new.transform(X_test_r_f_new)
all_names_RF=(["country_"+c for c in country_df.columns]+["genre_s"+c for c in genres_df.columns]+list(itog_preprocessing_r_f_new.get_feature_names_out()))
X_test_r_f_final_new=pd.DataFrame(np.concatenate([country_df.loc[X_test_r_f_new.index,:,],genres_df.loc[X_test_r_f_new.index,:,],X_test_r_f_final_new],axis=1),columns=all_names_RF)
X_train_r_f_final_new=pd.DataFrame(np.concatenate([country_df.loc[X_train_r_f_new.index,:,],genres_df.loc[X_train_r_f_new.index,:,],X_train_r_f_final_new],axis=1),columns=all_names_RF)



def train_model_RF(X_train, X_test, y_train, y_test):
    grid=GridSearchCV(RandomForestClassifier(),parametrs_grid,cv=4,scoring="f1",n_jobs=-1)
    grid.fit(X_train,y_train)
    best_model=grid.best_estimator_
    predictions=best_model.predict(X_test)
    report=classification_report(y_test,predictions)
    return best_model,predictions,report

(best_model_new,predictions_r_f_new,
 report_r_f_new)=train_model_RF(X_train_r_f_final_new, X_test_r_f_final_new, y_train_r_f, y_test_r_f)

print("FEAT.ENGIN")
print(report_r_f_new)
# Сравнение модели RandomForest с доб. новых признаков с обычной моделью с базовыми признаками
print("NORMAL")
print(report_r_f_grid)



feature_importance=pd.DataFrame({
    "feature":X_train_r_f_final_new.columns,
    "importance":best_model_new.feature_importances_
})
feature_importance=feature_importance.sort_values(by="importance",ascending=False)


#                      feature        importance
# 109                 kol__budget    0.226098
# 111      kol__Budget_per_minute    0.201208
# 108                kol__runtime    0.060178
# 110                   kol__year    0.050686
# 159  cat__company_Not a Company    0.048894
# ..                          ...         ...
# 35                   country_GP    0.000000
# 17                   country_CM    0.000000
# 6                    country_AW    0.000000
# 80                   country_SK    0.000000
# 82                   country_TN    0.000000
# ИСХОДЯ ИЗ ДАННЫХ ПО ВЕЛИЧИНЕ ВАЖНОСТИ ПРИЗНАКОВ В МОДЕЛИ RANDOM FOREST МОЖНО СДЕЛАТЬ ВЫВОД ЧТО ПРИЗНАКИ СТРАН ДЛЯ ЭТОЙ МОДЕЛИ НЕ СЫГРАЛИ ВООБЩЕ НИКАКОЙ РОЛИ
