
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from scipy.sparse.linalg import svds

def load_data(file_path):
    data = pd.read_csv(file_path)
    data = data[['user_id', 'product_id', 'rating', 'product_name', 'category']]
    data['rating'] = pd.to_numeric(data['rating'], errors='coerce')
    data.dropna(subset=['rating'], inplace=True)
    data.drop_duplicates(inplace=True)
    return data

def prepare_matrices(data):
    user_item_matrix = data.pivot(index='user_id', columns='product_id', values='rating')
    interaction_matrix = user_item_matrix.fillna(0).values
    U, sigma, Vt = svds(interaction_matrix, k=20)
    sigma = np.diag(sigma)
    predicted_ratings = np.dot(np.dot(U, sigma), Vt)
    user_predicted_ratings = pd.DataFrame(predicted_ratings, index=user_item_matrix.index, columns=user_item_matrix.columns)
    return user_predicted_ratings, user_item_matrix

def recommend_products(user_id, user_predicted_ratings, num_recommendations=5):
    if user_id not in user_predicted_ratings.index:
        return []
    user_ratings = user_predicted_ratings.loc[user_id]
    user_ratings = user_ratings.sort_values(ascending=False).head(num_recommendations)
    return user_ratings.index.tolist()

# Streamlit UI
st.title("E-commerce Product Recommendation System👜")

uploaded_file = st.file_uploader("Upload your dataset (CSV)", type="csv")
if uploaded_file is not None:
    data = load_data(uploaded_file)
    st.write("Dataset Loaded:", data.head())
    st.balloons()


    user_predicted_ratings, user_item_matrix = prepare_matrices(data)

    st.sidebar.title("Recommendation Options")
    user_id = st.sidebar.selectbox("Select User ID", options=user_item_matrix.index)
    num_recommendations = st.sidebar.slider("Number of Recommendations", 1, 20, 5)

    if st.sidebar.button("Get Recommendations"):
        recommendations = recommend_products(user_id, user_predicted_ratings, num_recommendations)
        if recommendations:
            recommended_products = data[data['product_id'].isin(recommendations)][['product_id', 'product_name', 'category']].drop_duplicates()
            st.write("Recommended Products:")
            st.table(recommended_products)
        else:
            st.write("No recommendations available for the selected user.")

