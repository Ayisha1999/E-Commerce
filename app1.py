import streamlit as st
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
def load_data(file):
    try:
        data = pd.read_csv(file)
        required_cols = ['user_name', 'product_id', 'rating', 'product_name', 'category']
        missing = [col for col in required_cols if col not in data.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
            return None
        data['rating'] = pd.to_numeric(data['rating'], errors='coerce')
        data.dropna(subset=['product_name', 'rating'], inplace=True)
        data.drop_duplicates(subset='product_name', inplace=True)
        return data
    except Exception as e:
        st.error(f"Error loading file: {e}")
        return None

# Recommend similar products
def recommend_similar_products(product_name, data, num_recommendations=5):
    pivot = data.pivot_table(index='product_id', columns='user_name', values='rating').fillna(0)
    similarity = cosine_similarity(pivot)
    similarity_df = pd.DataFrame(similarity, index=pivot.index, columns=pivot.index)

    product_id = data[data['product_name'] == product_name]['product_id'].values
    if len(product_id) == 0:
        return pd.DataFrame()
    product_id = product_id[0]

    similar_ids = similarity_df[product_id].sort_values(ascending=False)[1:num_recommendations+1].index
    recommended = data[data['product_id'].isin(similar_ids)][['product_id', 'product_name', 'category']].drop_duplicates()
    return recommended

# App UI
st.set_page_config("Amazon Product Recommendation", layout="wide")
st.title("🛍️ Amazon Product Search & Recommendation")

uploaded_file = st.file_uploader("📤 Upload your Amazon-style CSV dataset", type=["csv"])

if uploaded_file:
    data = load_data(uploaded_file)
    if data is not None:
        st.success("✅ File loaded successfully!")
        st.dataframe(data[['product_name', 'category', 'rating']].head())

        st.sidebar.header("🔧 Search & Recommendation Options")

        keyword = st.sidebar.text_input("Search product name (e.g. laptop, mobile)")
        min_rating = st.sidebar.slider("Minimum Rating", 0.0, 5.0, 3.0, 0.5)
        num_recommendations = st.sidebar.slider("Number of Recommendations", 1, 20, 5)

        # Filter by search and rating
        filtered_data = data.copy()
        if keyword:
            filtered_data = filtered_data[filtered_data['product_name'].str.contains(keyword, case=False, na=False)]
        filtered_data = filtered_data[filtered_data['rating'] >= min_rating]

        if not filtered_data.empty:
            st.subheader(f"🔎 Search Results for: **{keyword}** with Rating ≥ {min_rating}")
            st.dataframe(filtered_data[['product_name', 'category', 'rating']].drop_duplicates())

            selected_product = st.selectbox("Pick a product to see similar recommendations", filtered_data['product_name'].unique())

            if st.button("🔁 Recommend Similar Products"):
                similar = recommend_similar_products(selected_product, data, num_recommendations)
                if not similar.empty:
                    st.subheader(f"Products similar to: **{selected_product}**")
                    st.table(similar[['product_name', 'category']])
                else:
                    st.warning("No similar products found.")
        else:
            st.warning("⚠️ No matching products. Try changing the keyword or rating.")
    else:
        st.error("❌ Could not load dataset. Please check column names.")
else:
    st.info("📁 Please upload a CSV file to get started.")
