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
from classification import r_forest,learning_r_forest,prepare_r_forest,prepare_r_forest_new,learning_r_forest_new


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
df_r_forest=r_forest(df1)

X_train_r_f_final,X_test_r_f_final,y_train_r_f, y_test_r_f=prepare_r_forest(df_r_forest)
best_model_rndm,best_model_grid,predictions_r_f_grid,predictions_r_f_rndm=learning_r_forest(X_train_r_f_final,X_test_r_f_final,y_train_r_f, y_test_r_f)
report_r_f_grid = classification_report(y_test_r_f, predictions_r_f_grid)
report_r_f_rndm = classification_report(y_test_r_f, predictions_r_f_rndm)
print(df_r_forest.columns)
print(df_r_forest["profitable"].value_counts())
# Можно заметить что сильного дисбаланса классов не прослеживается:
# 1    2585
# 0    2218





# print(report_r_f_rndm)
# print(grid_r_f.best_params_)
# print(rndm_r_f.best_params_)
# МОЖНО ЗАМЕТИТЬ ЧТО С ИЗМЕНЕНИЕМ С GridSearchCV на RandomizedSearchCV В ЦЕЛОМ НЕ УЛУЧШИЛО КАЧЕСТВО МОДЕЛИ
# ЛУЧШИЕ ПАРАМЕТРЫ КАЖДОГО МЕТОДА ПОДБОРА ГИПЕРПАРАМЕТРОВ:
# GridSearchCV: {'criterion': 'entropy', 'max_depth': 10, 'min_samples_leaf': 2, 'min_samples_split': 5, 'n_estimators': 100}
# RandomizedSearchCV: {'n_estimators': 100, 'min_samples_split': 5, 'min_samples_leaf': 2, 'max_depth': 10, 'criterion': 'gini'}

# FEATURE ENGINEERING



#СОЗДАНИЕ НОВОЙ МОДЕЛИ RANDOM_FOREST С ДОБАВЛЕНИЕМ НОВЫХ ПРИЗНАКОВ
X_train_r_f_final_new,X_test_r_f_final_new,y_train_r_f_new, y_test_r_f_new=prepare_r_forest_new(df_r_forest,df1,country_df,genres_df)
# ПОЛУЧЕНИЕ ЛУЧШЕЙ МОДЕЛИ,ОТЧЕТА И ПРЕСКАЗАНИЯ МОДЕЛИ С ЛУЧШИМИ ГИПЕРПАРАМЕТРАМИ ПОДОБРАННЫМИ ПО КРОСС ВАЛИДАЦИИ
best_model_new, predictions_r_f_new, report_r_f_new=learning_r_forest_new(X_train_r_f_final_new,X_test_r_f_final_new,y_train_r_f_new, y_test_r_f_new)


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
