import streamlit as st
import pandas as pd
from sklearn.cluster import KMeans

st.title("Customer Segmentation using K-Means")

data = pd.read_csv("Mall_Customers.csv")

X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

kmeans = KMeans(n_clusters=5, random_state=42)
data['Cluster'] = kmeans.fit_predict(X)

st.write("Dataset with Clusters:")
st.write(data)

st.write("Cluster Centers:")
st.write(kmeans.cluster_centers_)