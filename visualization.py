# В ДАННОМ ФАЙЛЕ МЫ БУДЕМ СТРОИТЬ РАЗЛИЧНЫЕ ГРАФИКИ, ДЛЯ БОЛЕЕ НАГЛЯДНОГО
# ОПРЕДЕЛЕНИЯ РАЗЛИЧНЫХ ЗАВИСИМОСТЕЙ И ДРУГОЙ ВАЖНОЙ ИНФОРМАЦИИ ИЗ ДАННЫХ
import seaborn as sns
import matplotlib.pyplot as plt


# Данный график показывает, частотное распределение рейтингов фильмов в нашем датасете
def rating_films(movies):
    fig,ax=plt.subplots(figsize=(10,5))
    sns.histplot(data=movies,x="vote_average",bins=40,ax=ax,edgecolor="red",alpha=0.85,color="#438FAD")
    ax.set_title("Rating_films")
    plt.show()


# Данный график показывает, какой бюджет встречается у различных фильмов
def budget_films(movies):
    fig,ax=plt.subplots(figsize=(10,5))
    sns.histplot(data=movies,x="budget",bins=20,log_scale=True,color="#438FAD",edgecolor="red",ax=ax)
    plt.title("Budget_films")
    plt.show()


def films_period(movies):
    fig,ax=plt.subplots(figsize=(10,5))
    sns.histplot(data=movies,x="runtime",bins=48,color="#438FAD",edgecolor="red",ax=ax)
    plt.title("Period_of_films")
    plt.show()



def ratings_by_genres(movies):
    fig,ax=plt.subplots(figsize=(10,5))
    sns.boxplot(data=movies,x="genres",y="vote_average",color="#438FAD",edgecolor="red")
    ax.set_title("Rating_by_genre")
    plt.show()
