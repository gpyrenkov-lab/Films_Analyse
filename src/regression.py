import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report,mean_squared_error,r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer



def linear_regression1(movies):
    imputer=SimpleImputer(strategy="median")
    X_linear_regression1 = movies[["square_budget", "log_budget", "runtime", "budget", "revenue", "popularity", "year","cnt_actors","cnt_crew","cnt_male_actors","cnt_female_actors"]]
    y = movies["vote_average"]
    linear_model1 = LinearRegression()
    X_train_lr1, X_test_lr1, y_train_lr1, y_test_lr1 = train_test_split(X_linear_regression1, y, random_state=42)
    X_train_lr1_imputer = imputer.fit_transform(X_train_lr1)
    X_test_lr1_imputer = imputer.transform(X_test_lr1)

    linear_model1.fit(X_train_lr1_imputer, y_train_lr1)
    predictions_lr1 = linear_model1.predict(X_test_lr1_imputer)
    predictions_lr1_train = linear_model1.predict(X_train_lr1_imputer)
    MSE_test_lr1 = mean_squared_error(y_test_lr1, predictions_lr1)
    MSE_train_lr1 = mean_squared_error(y_train_lr1, predictions_lr1_train)
    R2_lr1 = (linear_model1.score(X_test_lr1_imputer, y_test_lr1))
    print(f"R2:{R2_lr1}")

    residuals_abs_linear_model = abs(y_test_lr1 - predictions_lr1)
    print(f"MSE_train_lr1:{MSE_train_lr1}")
    print(f"MSE_test_lr1:{MSE_test_lr1}")
    # из результатов предсказний можно понять что линейная регрессия, используя данные признаки довольно плохо выполняет свою задачу
    df_for_linear_model = pd.DataFrame(
        {"predictions": predictions_lr1.round(2), "residuals": residuals_abs_linear_model.round(2),
         "real_target": y_test_lr1, "year": movies.loc[y_test_lr1.index, "year"]})
    # print(df_for_linear_model)
    # получили таблицу для более удобной визуализации ошибок модели
    return linear_model1,predictions_lr1,MSE_test_lr1,R2_lr1,df_for_linear_model



def linear_regression2(movies):
    imputer=SimpleImputer(strategy="median")
    X_linear_regression2 = movies[["year", "country", "runtime", "budget", "revenue", "popularity", "only_genres", "company","cnt_actors","cnt_crew","cnt_male_actors","cnt_female_actors"]]
    y = movies["vote_average"]
    X_train_lr2, X_test_lr2, y_train_lr2, y_test_lr2 = train_test_split(X_linear_regression2, y, random_state=42)
    X_train_numeric_lr2 = X_train_lr2.drop(columns=["only_genres", "country", "company"])
    X_test_numeric_lr2 = X_test_lr2.drop(columns=["only_genres", "country", "company"])
    X_train_numeric_lr2_imputer = imputer.fit_transform(X_train_numeric_lr2)
    X_test_numeric_lr2_imputer = imputer.transform(X_test_numeric_lr2)

    encoder = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
    X_encoded_train_lr_2 = (encoder.fit_transform(X_train_lr2[["only_genres", "country", "company"]]))
    X_encoded_test_lr_2 = (encoder.transform(X_test_lr2[["only_genres", "country", "company"]]))

    X_train_lr2_final = np.concatenate([X_encoded_train_lr_2, X_train_numeric_lr2_imputer], axis=1)
    X_test_lr2_final = np.concatenate([X_encoded_test_lr_2, X_test_numeric_lr2_imputer], axis=1)

    model_lr2 = LinearRegression()
    model_lr2.fit(X_train_lr2_final, y_train_lr2)
    predictions_lr2 = model_lr2.predict(X_test_lr2_final)
    R2_lr2 = r2_score(y_test_lr2, predictions_lr2)
    print(f"R2_lr2:{R2_lr2} ")
    MSE_lr2 = mean_squared_error(y_test_lr2, predictions_lr2)
    return model_lr2,predictions_lr2,MSE_lr2,R2_lr2


def regression_compare(MSE_test_lr1,MSE_lr2,R2_lr1,R2_lr2):
    print(f"MSE1:{MSE_test_lr1}")
    print(f"MSE2:{MSE_lr2}")
    print(f"R2_lr1:{R2_lr1}")
    print(f"R2_lr2:{R2_lr2}")

# По результатм качетсва 2-х моделей можно сделать предположение что предсказывать рейтинг фильма благодаря линейной регрессии очень плохая идея
# поскольку закономерности могут быть вообще не линейными

