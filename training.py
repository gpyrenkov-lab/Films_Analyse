import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

movies = pd.DataFrame({
    "title": [
        "Avatar", "Titanic", "Inception", "Interstellar",
        "Joker", "Gladiator", "The Matrix", "Dune",
        "Parasite", "The Batman", "Oppenheimer", "Barbie",
        "The Avengers", "Whiplash", "Frozen", "John Wick",
        "La La Land", "The Godfather", "Tenet", "Coco",
        "Deadpool", "The Notebook", "Gravity", "Django"
    ],

    "genre": [
        "Sci-Fi", "Drama", "Sci-Fi", "Sci-Fi",
        "Drama", "Action", "Sci-Fi", "Sci-Fi",
        "Thriller", "Action", "Drama", "Comedy",
        "Action", "Drama", "Animation", "Action",
        "Drama", "Drama", "Sci-Fi", "Animation",
        "Action", "Romance", "Sci-Fi", "Action"
    ],

    "country": [
        "USA", "USA", "UK", "USA",
        "USA", "Italy", "USA", "UK",
        "South Korea", "USA", "UK", "USA",
        "USA", "USA", "USA", "USA",
        "USA", "USA", "UK", "USA",
        "USA", "USA", "USA", "USA"
    ],

    "year": [
        2009, 1997, 2010, 2014,
        2019, 2000, 1999, 2021,
        2019, 2022, 2023, 2023,
        2012, 2014, 2013, 2014,
        2016, 1972, 2020, 2017,
        2016, 2004, 2013, 2012
    ],

    "budget": [
        237, 200, 160, 165,
        55, 103, 63, 165,
        11, 185, 100, 145,
        220, 3, 150, 25,
        30, 6, 205, 175,
        58, 29, 100, 100
    ],

    "revenue": [
        2900, 2200, 830, 700,
        1070, 460, 470, 400,
        260, 770, 950, 1450,
        1500, 450, 1280, 90,
        440, 250, 360, 800,
        780, 115, 720, 425
    ],

    "rating": [
        7.6, 7.9, 8.3, 8.5,
        8.1, 8.0, 8.6, 7.8,
        8.5, 7.8, 8.6, 7.0,
        7.7, 8.5, 7.3, 7.4,
        7.9, 8.7, 7.3, 8.2,
        7.6, 7.1, 7.8, 8.4
    ],

    "runtime": [
        162, 194, 148, 169,
        122, 155, 136, 155,
        132, 176, 180, 114,
        143, 107, 102, 101,
        128, 175, 150, 105,
        108, 123, 91, 165
    ]
})

sns.set_theme(style="whitegrid")

print(movies.head())

count_genres=movies["genre"].value_counts().index
print(count_genres)

fig,ax=plt.subplots(figsize=(10,5))
sns.countplot(data=movies,y="genre",order=count_genres,edgecolor="red",ax=ax)
ax.set_title("COUNT_GENRES")
ax.set_ylabel("Genres")
plt.show()


fig,ax=plt.subplots(figsize=(10,5))
sns.barplot(data=movies,x="genre",order=count_genres,y="rating",edgecolor="red",ax=ax,estimator="mean")
ax.set_title("Rating_Films")
plt.show()


fig,ax=plt.subplots(figsize=(10,5))
sns.boxplot(data=movies,x="genre",y="rating",ax=ax)
plt.show()