import pandas as pd
import logging
import os

# Configure logging
os.makedirs('logs', exist_ok=True)
logging.basicConfig(filename='logs/data_loader.log', level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s')

def load_data(file_path='data/BankCustomerData.csv'):
    """
    Load the raw customer data from CSV.
    """
    logging.info(f"Starting data load from {file_path}")
    try:
        df = pd.read_csv(file_path)
        logging.info(f"Data loaded successfully. Shape: {df.shape}")
        return df
    except FileNotFoundError:
        logging.error(f"File not found: {file_path}")
        raise
    except Exception as e:
        logging.error(f"Error loading data: {str(e)}")
        raise