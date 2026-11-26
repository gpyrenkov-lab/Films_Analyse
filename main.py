import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split


df=pd.read_csv("data/movie_blockbusters.csv")
print(df.head(3))
print(df.isna().sum())
print(df.info())
print(df.describe())
print(df.columns)
print(df["blockbuster"].value_counts())
# ЗАКОНЧИЛИ ПЕРВИЧНЫЙ ОСМОТР И ОБРАБОТКУ ДАННЫХ

# ----------------------------------
# НАЧИНАЕМ ПРОВЕРКУ РАЛИЧНЫЙ ГИПОТЕЗ

# 1.УЗНАЕМ НАСКОЛЬК СИЛЬНО СВЯЗАН БЮДЖЕТ ФИЛЬМА С ГОДОМ ВЫПУСКА

year=df["year"]
budget_usd=df["budget_usd"]
correalion1=year.corr(budget_usd).round(2)
print(correalion1)
sns.scatterplot(data=df,x="year",y="budget_usd")
# plt.show()

# 2. ТЕПЕРЬ УЗНАЕМ НАСКОЛЬКО СИЛЬНО СВЗАН РЕЙТИНГ С БЮДЖЕТОМ ФИЛЬМА

rating=df["rating"]
x2=df["budget_usd"]
correlation2=rating.corr(budget_usd).round(2)
correlation2_spearman=rating.corr(budget_usd,method="spearman")
print(correlation2)
print(correlation2_spearman)
sns.scatterplot(data=df,x="rating",y="budget_usd")
# plt.show()

# 3. ТЕПЕРЬ УЗНАЕМ НАСКОЛЬКО СИЛЬНО ЗАВИСИТ КОЛ-ВО ЛЮДЕЙ,ГОЛОСОВАВШИХ И РЕЙТИНГ ФИЛЬМА
vote=df["vote_count"]
correalion3=vote.corr(rating)
print(correalion3)
sns.scatterplot(data=df,x="vote_count",y="rating")
# plt.show()

# КАКОЕ КОЛ-ВО ФИЛЬМОВ БЫЛО СНЯТО В КАЖДОМ ДЕСЯТИЛЕТИИ
sns.countplot(data=df,x="decade")
# plt.show()


# У БЛОКБАСТЕРОВ БЮДЖЕТ ВЫШЕ ЧЕМ У ОБЫЧНЫХ ФИЛЬМОВ?
median_bud_blockbuster=df[df["blockbuster"]==1]["budget_usd"].median()
median_default_blockbuster=df[df["blockbuster"]==0]["budget_usd"].median()
print(median_bud_blockbuster)
print(median_default_blockbuster)






# ПЕРЕХОДИМ К ОБУЧЕНИЮ  МОДЕЛЕЙ ДЛЯ РАЗЛИЧНЫХ ЗАДАЧ
# 1.1 СПЕРВА ОБУЧИМ МНОЖЕСТВЕННУЮ ЛИНЕЙНУЮ РЕГРЕССИЮ
# ПЫТАЕМСЯ ПРЕДСКАЗАТЬ РЕЙТИНГ ФИЛЬМА ИСПОЛЬЗУЯ САМЫЕ ОСНОВНЫЕ КОЛИЧЕСТВЕННЫЕ ПРИЗНАКИ
X_linear_regression1=df[["year","runtime_min","budget_usd","revenue_usd","popularity"]]
y=df["rating"]
linear_model1=LinearRegression()
X_train_lr1,X_test_lr1,y_train_lr1,y_test_lr1=train_test_split(X_linear_regression1,y,random_state=42)


linear_model1.fit(X_train_lr1, y_train_lr1)
predictions=linear_model1.predict(X_test_lr1)
R2=(linear_model1.score(X_test_lr1,y_test_lr1 ))
print(f"R2:{R2}")
residuals_abs_linear_model=abs(y_test_lr1-predictions)
print(residuals_abs_linear_model)
# из результатов предсказний можно понять что линейная регрессия, используя данные признаки довольно плохо выполняет свою задачу
df_for_linear_model=pd.DataFrame({"predictions":predictions.round(2),"residuals":residuals_abs_linear_model.round(2),"real_target":y_test_lr1,"decade":df.loc[y_test_lr1.index,"decade"]})
print(df_for_linear_model)
# получили таблицу для более удобной визуализации ошибок модели
plt.figure(figsize=(10,5))
plt.scatter(
    df_for_linear_model["real_target"],
    df_for_linear_model["residuals"]
)
plt.title("RESIDUALS_vs_TARGET")
plt.xlabel("real_target")
plt.ylabel("residuals")
# plt.show()
# данный график нам показывает при каких реальных значениях рейтинга модель  совершает наиболее значительные ошибки!

plt.figure(figsize=(10,5))
plt.bar(
    df_for_linear_model["decade"],
    df_for_linear_model["residuals"])
plt.title("RESIDUALS_DECADE")
# plt.show()
# Здесь мы определили в каких десятилетях модель совершала наибольшие ошибки
# Вывод наша модель довольно плохо предсказывает рейтинг и основной причиной этому служит именно нехватка признаков

# 1.2 Добавим в нашу модель дополнительные категориальные признаки(преобразовав их в бинарные) и посмотрим как измениться качество нашей модели
print(df.dtypes)
print(df.dtypes[df.dtypes=="str"].index)
# encoder=OneHotEncoder(sparse_output=False,handle_unknown="ignore")
# genre_encoded=(encoder.fit_transform(df[["genre"]]))
# genre_df=pd.DataFrame(
#     genre_encoded,
#     columns=encoder.get_feature_names_out(["genre"]),
#     index=df.index
# )
# X2_linear_model=pd.concat([X_linear_regression1,genre_df,df["profit_usd"]],axis=1)
# print(X2_linear_model)

