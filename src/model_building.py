import pandas as pd
from umap import UMAP
from sklearn.cluster import KMeans
import logging
import os
import yaml
from data_loader import load_data
from preprocessor import preprocess_data
import pickle

# Configure logging
os.makedirs('logs', exist_ok=True)
logging.basicConfig(filename='logs/model_builder.log', level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s')

def build_models():
    # --- Load parameters from params.yaml ---
    with open('params.yaml', 'r') as f:
        params = yaml.safe_load(f)
    logging.info("Loaded parameters from params.yaml")

    # --- Load and Preprocess Data ---
    df = load_data()
    train_scaled_data, scaler = preprocess_data(df, is_training=True)

    # --- Fit Models using loaded parameters ---
    umap_model = UMAP(**params['umap'], force_approximation_algorithm=True)
    X_umap = umap_model.fit_transform(train_scaled_data)
    
    kmeans = KMeans(**params['kmeans'])
    kmeans.fit(X_umap)
    
    logging.info("All models trained successfully")

    # --- Save Models and Scaler to a local directory ---
    model_dir = 'saved_models'
    os.makedirs(model_dir, exist_ok=True) 

    with open(os.path.join(model_dir, 'umap_model.pkl'), 'wb') as f:
        pickle.dump(umap_model, f)
    with open(os.path.join(model_dir, 'kmeans_model.pkl'), 'wb') as f:
        pickle.dump(kmeans, f)
    with open(os.path.join(model_dir, 'scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)
    
    logging.info(f"Models and scaler saved to '{model_dir}' directory")
    print(f"Models and scaler saved successfully to '{model_dir}'.")

if __name__ == "__main__":
    build_models()