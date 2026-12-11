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
from visualization import rating_films,budget_films,films_period
from regression import linear_regression1,linear_regression2,regression_compare
from FEATURE_ENGINERING import feature_engineering_r_forest,feature_engineering_df1
from classification import r_forest,learning_r_forest,prepare_r_forest,prepare_r_forest_new,learning_r_forest_new


movies,genres_df,country_df,names_directors=prepare_data()
movies=feature_engineering_df1(movies)
print(movies.columns)
rating_films(movies)
# budget_films(movies)
# films_period(movies)



#
# # # print(movies.head(3))
# # # print(movies.isna().sum())
# # # print(movies.info())
# # # print(movies.describe())
# #
# #
# linear_model1,predictions_lr1,MSE_test_lr1,R2_lr1,df_for_linear_model=linear_regression1(movies)
#
#
#
# #
# # # ----------------------------------
# # # НАЧИНАЕМ ПРОВЕРКУ РАЛИЧНЫЙ ГИПОТЕЗ
#
#
# #
# # # ПЕРЕХОДИМ К ОБУЧЕНИЮ  МОДЕЛЕЙ ДЛЯ РАЗЛИЧНЫХ ЗАДАЧ
# # # 1.1 СПЕРВА ОБУЧИМ МНОЖЕСТВЕННУЮ ЛИНЕЙНУЮ РЕГРЕССИЮ
# # # ПЫТАЕМСЯ ПРЕДСКАЗАТЬ РЕЙТИНГ ФИЛЬМА ИСПОЛЬЗУЯ САМЫЕ ОСНОВНЫЕ КОЛИЧЕСТВЕННЫЕ ПРИЗНАКИ
# linear_model1,predictions_lr1,MSE_test_lr1,R2_lr1,df_for_linear_model=linear_regression1(movies)
#
#
#
#
#
# # plt.figure(figsize=(10,5))
# # plt.scatter(
# #     df_for_linear_model["real_target"],
# #     df_for_linear_model["residuals"]
# # )
# # plt.title("RESIDUALS_vs_TARGET")
# # plt.xlabel("real_target")
# # plt.ylabel("residuals")
# # plt.show()
# # # данный график нам показывает при каких реальных значениях рейтинга модель  совершает наиболее значительные ошибки!
# #
# # plt.figure(figsize=(10,5))
# # plt.bar(
# #     df_for_linear_model["year"],
# #     df_for_linear_model["residuals"])
# # plt.xlabel("year")
# # plt.ylabel("residuals")
# # plt.title("RESIDUALS_DECADE")
# # # plt.show()
# # # # Здесь мы определили в каких десятилетях модель совершала наибольшие ошибки
# # # # Вывод наша модель довольно плохо предсказывает рейтинг и основной причиной этому служит именно нехватка признаков
# # # # -----------------------
# # # # 1.2 Добавим в нашу модель дополнительные категориальные признаки(преобразовав их в бинарные) и посмотрим как измениться качество нашей модели
# # #
# # #
# #
# #
# #
# # model_lr2,predictions_lr2,MSE_lr2,R2_lr2=linear_regression2(movies)
# # regression_compare(MSE_test_lr1,MSE_lr2,R2_lr1,R2_lr2)
# #
# #
# #
# #
# #
# # print(f"Жанров:{movies["only_genres"].nunique()}")
# # print(f"Компаний:{movies["company"].nunique()}")
# # print(f"Стран:{movies["country"].nunique()}")
#
#
#
#
#
#
#
# print("----------------------------------------------------")
# # ТЕПЕРЬ ПЕРЕХОДИМ К ЗАДАЧАМ КЛАССИФИКАЦИИ
# # ОСНОВНАЯ ЦЕЛЬ И ЗАДАЧА ДАННОГО ИССЛЕДОВАНИЯ-ИССЛЕДОВАТЬ ВОЗМОЖНОСТЬ ПРОГНОЗИРОВАНИЯ ПРИБЫЛЬНОСТИ ФИЛЬМА НА ОСНОВЕ ЕГО ХАРАКТЕРИСТИК,
# # ДОСТУПНЫХ ДО ВЫХОДА В ПРОКАТ.
#
# # Пытаемся отнести фильм к классу окупится или нет, еще до показа самого фильма.
# df_r_forest=feature_engineering_r_forest(movies)
# df_r_forest=r_forest(movies)
#
# df_r_forest=feature_engineering_r_forest(df_r_forest)
# X_train_r_f_final,X_test_r_f_final,y_train_r_f, y_test_r_f=prepare_r_forest(df_r_forest,names_directors)
# best_model_rndm,best_model_grid,predictions_r_f_grid,predictions_r_f_rndm,grid_r_f,rndm_r_f,compare_train_test_gr=learning_r_forest(X_train_r_f_final,X_test_r_f_final,y_train_r_f, y_test_r_f)
# print(compare_train_test_gr)
#
#
# report_r_f_grid = classification_report(y_test_r_f, predictions_r_f_grid)
# report_r_f_rndm = classification_report(y_test_r_f, predictions_r_f_rndm)
#
# print(report_r_f_grid)
# # REPORT_R_F_GRID
# #               precision    recall  f1-score   support
# #
# #            0       0.76      0.73      0.74       444
# #            1       0.77      0.80      0.79       517
# #
# #     accuracy                           0.77       961
# #    macro avg       0.77      0.76      0.76       961
# # weighted avg       0.77      0.77      0.77       961
# #
#
# # REPORT_R_F_RANDOM
# #               precision    recall  f1-score   support
# #
# #            0       0.75      0.72      0.74       444
# #            1       0.77      0.80      0.78       517
# #
# #     accuracy                           0.76       961
# #    macro avg       0.76      0.76      0.76       961
# # weighted avg       0.76      0.76      0.76       961
#
# # print(report_r_f_rndm)
#
#
# # print(df_r_forest["profitable"].value_counts())
# # Можно заметить что сильного дисбаланса классов не прослеживается:
# # 1    2585
# # 0    2218
#
#
# # print(grid_r_f.best_params_)
# # print(rndm_r_f.best_params_)
# # МОЖНО ЗАМЕТИТЬ ЧТО С ИЗМЕНЕНИЕМ С GridSearchCV на RandomizedSearchCV УЛУЧШИЛИСЬ Precision для класса 0, повысился f1_score для 1 класса
# # ЛУЧШИЕ ПАРАМЕТРЫ КАЖДОГО МЕТОДА ПОДБОРА ГИПЕРПАРАМЕТРОВ:
# # GridSearchCV: {'criterion': 'gini', 'max_depth': 10, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 100}
# # RandomizedSearchCV: {'n_estimators': 100, 'min_samples_split': 5, 'min_samples_leaf': 2, 'max_depth': 10, 'criterion': 'gini'}
#
# # Из-за совсем небольших значений гиперпараметров min_samples_split and min_samples_leaf проверим на переобучение эту модель!
# # accuracy_train  accuracy_test  ...  roc_auc_train  roc_auc_test
# #   0.784748       0.766909  ...        0.76174        0.777249
#
#
#
#
#
#
#
#
#
# #СОЗДАНИЕ НОВОЙ МОДЕЛИ RANDOM_FOREST С ДОБАВЛЕНИЕМ НОВЫХ ПРИЗНАКОВ
# # X_train_r_f_final_new,X_test_r_f_final_new,y_train_r_f_new, y_test_r_f_new=prepare_r_forest_new(df_r_forest, movies, country_df, genres_df)
# # # ПОЛУЧЕНИЕ ЛУЧШЕЙ МОДЕЛИ,ОТЧЕТА И ПРЕСКАЗАНИЯ МОДЕЛИ С ЛУЧШИМИ ГИПЕРПАРАМЕТРАМИ ПОДОБРАННЫМИ ПО КРОСС ВАЛИДАЦИИ
# # best_model_new, predictions_r_f_new, report_r_f_new=learning_r_forest_new(X_train_r_f_final_new,X_test_r_f_final_new,y_train_r_f_new, y_test_r_f_new)
# #
# #
# # print("FEAT.ENGIN")
# # print(report_r_f_new)
# # # Сравнение модели RandomForest с доб. новых признаков с обычной моделью с базовыми признаками
# # print("NORMAL")
# # print(report_r_f_grid)
# #
# #
# #
# # feature_importance=pd.DataFrame({
# #     "feature":X_train_r_f_final_new.columns,
# #     "importance":best_model_new.feature_importances_
# # })
# # feature_importance=feature_importance.sort_values(by="importance",ascending=False)
# #
# #
# # #                      feature        importance
# # # 109                 kol__budget    0.226098
# # # 111      kol__Budget_per_minute    0.201208
# # # 108                kol__runtime    0.060178
# # # 110                   kol__year    0.050686
# # # 159  cat__company_Not a Company    0.048894
# # # ..                          ...         ...
# # # 35                   country_GP    0.000000
# # # 17                   country_CM    0.000000
# # # 6                    country_AW    0.000000
# # # 80                   country_SK    0.000000
# # # 82                   country_TN    0.000000
# # # ИСХОДЯ ИЗ ДАННЫХ ПО ВЕЛИЧИНЕ ВАЖНОСТИ ПРИЗНАКОВ В МОДЕЛИ RANDOM FOREST МОЖНО СДЕЛАТЬ ВЫВОД ЧТО ПРИЗНАКИ СТРАН ДЛЯ ЭТОЙ МОДЕЛИ НЕ СЫГРАЛИ ВООБЩЕ НИКАКОЙ РОЛИ
