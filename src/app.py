from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import logging
import os
from src.preprocessor import preprocess_data
import pickle

app = Flask(__name__)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

try:
    model_dir = 'saved_models'
    with open(os.path.join(model_dir, 'umap_model.pkl'), 'rb') as f:
        umap_model = pickle.load(f)
    with open(os.path.join(model_dir, 'kmeans_model.pkl'), 'rb') as f:
        kmeans_model = pickle.load(f)
    with open(os.path.join(model_dir, 'scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)

    logging.info("Models and scaler loaded successfully.")
except FileNotFoundError as e:
    logging.error(f"Model file not found: {e}.")
    raise

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    logging.info("Received prediction request")
    try:
        data = request.json
        logging.info(f"Received JSON data: {data}")
        data['day'] = data.get('day', np.random.randint(60, 215))
        data['poutcome'] = data.get('poutcome', np.random.choice(["unknown", "failure", "other", "success"]))
        valid_values = {
            'job': ["management", "technician", "entrepreneur", "blue-collar", "retired", "admin.", "services",
                    "self-employed", "unemployed", "housemaid", "student"],
            'marital': ["married", "single", "divorced", "unknown"],
            'education': ["primary", "secondary", "tertiary", "unknown"],
            'default': ["no", "yes"],
            'housing': ["no", "yes"],
            'loan': ["no", "yes"],
            'term_deposit': ["no", "yes"],
            'poutcome': ["unknown", "failure", "other", "success"]
        }

        for field, valid_vals in valid_values.items():
            if field in data and data[field] not in valid_vals:
                error_msg = f"Invalid value for {field}: {data[field]}. Must be one of {valid_vals}"
                logging.error(error_msg)
                return jsonify({'error': error_msg}), 400
            
        required_fields = ['age', 'job', 'marital', 'education', 'default', 'balance', 'housing', 'loan', 'term_deposit', 'day', 'poutcome']
        missing_fields = [field for field in required_fields if field not in data or data[field] is None]
        if missing_fields:
            error_msg = f"Missing required fields: {missing_fields}"
            logging.error(error_msg)
            return jsonify({'error': error_msg}), 400
        try:
            data['age'] = int(data['age'])
            data['balance'] = int(data['balance'])
            data['day'] = int(data['day'])
        except (ValueError, TypeError) as e:
            error_msg = f"Invalid numeric value: {str(e)}"
            logging.error(error_msg)
            return jsonify({'error': error_msg}), 400
        
        df = pd.DataFrame([data])
        logging.info(f"Input DataFrame shape: {df.shape}")
        X_scaled = preprocess_data(df, is_training=False, scaler=scaler)
        if X_scaled.empty:
            error_msg = "Preprocessing resulted in an empty DataFrame, likely due to invalid input values"
            logging.error(error_msg)
            return jsonify({'error': error_msg}), 400
        logging.info(f"Preprocessed data shape: {X_scaled.shape}")

        X_umap = umap_model.transform(X_scaled)
        logging.info(f"UMAP transformed data shape: {X_umap.shape}")
        
        cluster = kmeans_model.predict(X_umap)[0]
        logging.info(f"Predicted cluster index: {cluster}")
        cluster_map = {
            0: "Cluster 0: services and admin low earners",
            1: "Cluster 1: highly educated and high earners",
            2: "Cluster 2: skilled labours and retires"
        }.get(cluster, f"Unknown cluster: {cluster}")
        logging.info(f"Predicted cluster description: {cluster_map}")
        return jsonify({'cluster': cluster_map})
    except Exception as e:
        logging.error(f"Prediction error: {str(e)}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 8080)))