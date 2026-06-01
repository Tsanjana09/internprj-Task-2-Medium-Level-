import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = pd.read_csv("movies.csv")

cv = CountVectorizer()
genre_matrix = cv.fit_transform(movies["Genre"])
similarity = cosine_similarity(genre_matrix)

def recommend_movies(genre):

    matching_movies = movies[movies["Genre"].str.lower() == genre.lower()]

    if len(matching_movies) == 0:
        print("No movies found for this genre.")
        return

    print("\nRecommended Movies:")

    for movie in matching_movies["Movie"]:
        print(movie)

user_genre = input("Enter your favorite genre: ")

recommend_movies(user_genre)