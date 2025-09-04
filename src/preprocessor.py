import pandas as pd
from sklearn.preprocessing import StandardScaler
import logging
import os

# Configure logging
os.makedirs('logs', exist_ok=True)
logging.basicConfig(
    filename='logs/preprocessor.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def preprocess_data(df, is_training=True, scaler=None):
    """
    Preprocess the data:
      - Encode categoricals manually
      - Scale numerics
      - Balance data with SMOTEENN (training only)
    Returns:
      - Processed DataFrame (X + y together)
      - Scaler (fitted in training, reused in inference)
    """
    logging.info("Starting preprocessing")
    # print(df.head())

    # Define columns
    categorical_cols = ['job', 'marital', 'education', 'default',
                        'housing', 'loan', 'poutcome', 'term_deposit']
    numerical_cols = ['age', 'balance', 'day']

    # Manual mappings
    job_map = { "management": 1, "technician": 2, "entrepreneur": 3, "blue-collar": 4, 
                "retired": 5, "admin.": 6, "services": 7, "self-employed": 8, "unemployed": 9, 
                "housemaid": 10, "student": 11 }
    
    marital_map = { "married": 1, "single": 2, "divorced": 3 }
    education_map = { "primary": 1, "secondary": 2, "tertiary": 3, "unknown": 4 }
    housing_map = { "no": 0, "yes": 1 }
    default_map = { "no": 0, "yes": 1 }
    loan_map = { "no": 0, "yes": 1 }
    poutcome_map = { "unknown": 1, "failure": 2, "other": 3, "success": 4 }
    deposit_map = {"no": 0, "yes": 1}

    # Apply mappings
    if "job" in df: df["job"] = df["job"].map(job_map)
    if "marital" in df: df["marital"] = df["marital"].map(marital_map)
    if "education" in df: df["education"] = df["education"].map(education_map)
    if "default" in df: df["default"] = df["default"].map(default_map)
    if "housing" in df: df["housing"] = df["housing"].map(housing_map)
    if "loan" in df: df["loan"] = df["loan"].map(loan_map)
    if "poutcome" in df: df["poutcome"] = df["poutcome"].map(poutcome_map)
    if "term_deposit" in df: df["term_deposit"] = df["term_deposit"].map(deposit_map)

    df.dropna(inplace=True, axis=0)  
    logging.info(f"Dropped NA values, new shape: {df.shape}")
    logging.info("Categorical encoding completed")

    # ===== Scaling =====
    if is_training:
        df = df.drop(["duration", "pdays", "month", "previous", "contact", "campaign"], axis=1)
        scaler = StandardScaler()
        df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
        logging.info("Fitted scaler and scaled numerical features")

        return df, scaler
    else:
        # Use existing scaler
        df[numerical_cols] = scaler.transform(df[numerical_cols])
        logging.info("Applied existing scaler for inference")
        return df
