from sklearn.base import clone
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import classification_report
from .classification import learning_r_forest




# СОЗДАЕМ НОВЫЕ ПРИЗНАКИ ОТФИЛЬТРОВАННЫЕ ПО ЗНАЧИМОСТИ
def feature_selection_r_f(y_train_r_f,X_train_r_f_final,X_test_r_f_final,best_model_grid,best_model_rndm):
    selector_model = RandomForestClassifier()

    selector = SelectFromModel(selector_model, threshold="mean")

    selector.fit(X_train_r_f_final, y_train_r_f)
    X_test_r_f_final_selected = selector.transform(X_test_r_f_final)
    X_train_r_f_final_selected = selector.transform(X_train_r_f_final)
    grid=clone(best_model_grid)
    rndm=clone(best_model_rndm)
    grid.fit(X_train_r_f_final_selected,y_train_r_f)
    rndm.fit(X_train_r_f_final_selected,y_train_r_f)
    predictions_r_f_grid_sel=grid.predict(X_test_r_f_final_selected)
    predictions_r_f_rndm_sel=rndm.predict(X_test_r_f_final_selected)
    # ВОЗВРАЩАЕМ ПРЕДСКАЗАНИЯ GRIDSEARCHCV AND RANDOMIZEDSEARCHCV ОБУЧЕННЫЕ НА НОВЫХ ДАННЫХ(ОФЛИТРОВАННЫХ)
    return predictions_r_f_grid_sel,predictions_r_f_rndm_sel





