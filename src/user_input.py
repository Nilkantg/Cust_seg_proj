import requests
import json
import logging
import os
import numpy as np

# Configure logging
os.makedirs('logs', exist_ok=True)
logging.basicConfig(filename='logs/user_inputs.log', level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s')

def send_user_input_to_api():
    """
    Simulate user input and send to Flask API.
    """
    # Example user data (matches features after dropping columns)
    user_data = {
        'age': 58,
        'job': 'management',
        'marital': 'married',
        'education': 'tertiary',
        'default': 'no',
        'balance': 2143,
        'housing': 'yes',
        'loan': 'no',
        'term_deposit': 'yes'
    }

    user_data["day"] = np.random.randint(60, 215)
    # user_data["campaign"] = np.random.randint(1, 4)
    user_data["poutcome"] = np.random.choice(["unknown", "failure", "other", "success"])
    
    logging.info("Sending user input to API")
    response = requests.post('http://127.0.0.1:5000/predict', json=user_data)
    
    if response.status_code == 200:
        result = response.json()
        logging.info(f"Predicted Cluster: {result['cluster']}")
        print(f"Predicted Cluster: {result['cluster']}")
    else:
        logging.error(f"Error: {response.text}")
        print(f"Error: {response.text}")

if __name__ == "__main__":
    send_user_input_to_api()