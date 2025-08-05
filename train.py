import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
import joblib

df = pd.read_csv("movie_data.csv")

X = df[['Action', 'Comedy', 'Drama', 'Horror', 'Romance']]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = AgglomerativeClustering(n_clusters=5)
model.fit(X_scaled)

joblib.dump(model, "model_hierarchical.pkl")

joblib.dump(scaler, "scaler.pkl")

print("Model saved as model_hierarchical.pkl")
