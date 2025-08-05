from flask import Flask, render_template, request
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances_argmin_min

app = Flask(__name__)

# Load model and dataset
model = joblib.load("model_hierarchical.pkl")
df = pd.read_csv("movie_data.csv")

# Prepare features
X = df[['Action', 'Comedy', 'Drama', 'Horror', 'Romance']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
labels = model.labels_

# Define descriptive cluster labels
cluster_labels = {
    0: "🎥 Action Lover",
    1: "😂 Comedy Enthusiast",
    2: "❤️ Romantic Soul",
    3: "😱 Horror Buff",
    4: "🎭 Drama Devotee"
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    features = [
        float(request.form['action']),
        float(request.form['comedy']),
        float(request.form['drama']),
        float(request.form['horror']),
        float(request.form['romance'])
    ]

    user_scaled = scaler.transform([features])
    closest_idx, _ = pairwise_distances_argmin_min(user_scaled, X_scaled)
    cluster = labels[closest_idx[0]]

    label = cluster_labels.get(cluster, f"Cluster {cluster}")
    return render_template('index.html', result=f"You are a {label} 🎯")

if __name__ == '__main__':
    app.run(debug=True)
