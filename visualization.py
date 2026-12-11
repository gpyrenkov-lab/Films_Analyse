# В ДАННОМ ФАЙЛЕ МЫ БУДЕМ СТРОИТЬ РАЗЛИЧНЫЕ ГРАФИКИ, ДЛЯ БОЛЕЕ НАГЛЯДНОГО
# ОПРЕДЕЛЕНИЯ РАЗЛИЧНЫХ ЗАВИСИМОСТЕЙ И ДРУГОЙ ВАЖНОЙ ИНФОРМАЦИИ ИЗ ДАННЫХ
import seaborn as sns
import matplotlib.pyplot as plt


# Данный график показывает, частотное распределение рейтингов фильмов в нашем датасете
def rating_films(movies):
    sns.histplot(data=movies,x="vote_average",bins=40)
    plt.title("Rating films")
    plt.show()


# Данный график показывает, какой бюджет встречается у различных фильмов
def budget_films(movies):
    sns.histplot(data=movies,x="budget",bins=20,log_scale=True)
    plt.title("Budget_films")
    plt.show()


def films_period(movies):
    sns.histplot(data=movies,x="runtime",bins=48)
    plt.title("Period_of_films")
    plt.show()
