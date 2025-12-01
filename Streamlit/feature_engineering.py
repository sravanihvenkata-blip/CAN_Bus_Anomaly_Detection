import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

def calculate_rolling_volatility(df, window=5):
    """
    Calculates the rolling standard deviation of payload bytes.
    Args:
        df (pd.DataFrame): DataFrame containing 'data0'...'data7' and 'can_id'.
        window (int): Rolling window size.
    Returns:
        pd.Series: Rolling volatility values.
    """
    payload_cols = [f'data{i}' for i in range(8)]
    volatility = pd.Series(0.0, index=df.index)
    
    # Check if payload columns exist
    existing_cols = [col for col in payload_cols if col in df.columns]
    if not existing_cols:
        return volatility

    for col in existing_cols:
        # Group by CAN ID to calculate volatility per ID
        byte_std = df.groupby('can_id')[col].transform(lambda x: x.rolling(window=window, min_periods=1).std())
        volatility += byte_std.fillna(0)
        
    return volatility / len(existing_cols) if existing_cols else volatility

def calculate_hamming_distance(df):
    """
    Calculates the Hamming distance (bit flips) between consecutive payloads of the same CAN ID.
    Args:
        df (pd.DataFrame): DataFrame containing 'data0'...'data7' and 'can_id'.
    Returns:
        pd.Series: Hamming distance values.
    """
    payload_cols = [f'data{i}' for i in range(8)]
    existing_cols = [col for col in payload_cols if col in df.columns]
    
    if not existing_cols:
        return pd.Series(0, index=df.index)

    # Convert valid payload columns to uint8, fill NaNs with 0
    payload_df = df[existing_cols].fillna(0).astype(np.uint8)
    
    # Shift to get previous payload for the same CAN ID
    prev_payloads = payload_df.groupby(df['can_id']).shift(1).fillna(0).astype(np.uint8)
    
    current_payloads_np = payload_df.to_numpy()
    prev_payloads_np = prev_payloads.to_numpy()
    
    # XOR to find bit differences
    xor_results = np.bitwise_xor(current_payloads_np, prev_payloads_np)
    
    # Sum the bits (unpackbits expands uint8 to 8 bits)
    # axis=1 sums bits across all columns for each row
    return np.sum(np.unpackbits(xor_results, axis=1), axis=1)

def calculate_zero_ratio(df):
    """
    Calculates the ratio of zero bytes in the payload.
    """
    payload_cols = [f'data{i}' for i in range(8)]
    existing_cols = [col for col in payload_cols if col in df.columns]
    
    if not existing_cols:
        return pd.Series(0.0, index=df.index)
        
    payloads = df[existing_cols].fillna(0).to_numpy()
    zero_counts = (payloads == 0).sum(axis=1)
    return zero_counts / 8.0

def calculate_frequency_features(df, window=20):
    """
    Calculates Rolling IAT Mean and Frequency (Hz).
    Requires 'iat' column or 'timestamp'.
    """
    epsilon = 1e-9
    
    # Calculate IAT if missing but timestamp exists
    if 'iat' not in df.columns and 'timestamp' in df.columns:
        df = df.sort_values('timestamp')
        # Calculate global IAT or per-ID IAT? Usually per-ID for frequency analysis
        # But simple IAT is often diff of timestamp. 
        # Let's assume per-ID diff for accurate frequency of that ID
        df['iat'] = df.groupby('can_id')['timestamp'].diff().fillna(0)
    
    if 'iat' in df.columns:
        # Rolling Mean IAT
        df['iat_rolling_mean_20'] = df.groupby('can_id')['iat'].transform(lambda x: x.rolling(window=window, min_periods=1).mean())
        # Frequency = 1 / IAT
        df['frequency_hz'] = 1.0 / (df['iat_rolling_mean_20'] + epsilon)
        # Log IAT
        df['log_iat'] = np.log1p(df['iat'] + epsilon)
        
    return df

def add_new_id_feature(df, train_df_ref):
    """
    Adds 'is_new_id' flag based on reference training data.
    """
    if 'label' in train_df_ref.columns:
        # Assume normal label is 0 or 'Normal' or 'attack-free'
        # Check unique values to be safe, or assume 'label' column exists
        # Based on notebook 00, label is 'attack-free' or 0
        # Based on parquet loading in app.py, it might be mapped
        # We'll assume train_df_ref contains the Normal data we want to learn from.
        # Best to filter outside or check for common normal labels
        normal_labels = [0, 'Normal', 'attack-free']
        valid_ids = set(train_df_ref[train_df_ref['label'].isin(normal_labels)]['can_id'].unique())
    else:
        # If no label, assume all ref data is normal
        valid_ids = set(train_df_ref['can_id'].unique())
        
    df['is_new_id'] = df['can_id'].apply(lambda x: 1 if x not in valid_ids else 0)
    return df

def calculate_pca_features(df, features=None, n_components=2):
    """
    Calculates PCA components for the dataframe.
    """
    if features is None:
        # Default to data payload columns if available
        features = [f'data{i}' for i in range(8) if f'data{i}' in df.columns]
        if not features:
            return df
            
    x = df[features].fillna(0).values
    x = StandardScaler().fit_transform(x)
    
    pca = PCA(n_components=n_components)
    principalComponents = pca.fit_transform(x)
    
    for i in range(n_components):
        df[f'pca_{i+1}'] = principalComponents[:, i]
        
    return df

def calculate_tsne_features(df, features=None, n_components=2, perplexity=30, n_iter=1000):
    """
    Calculates t-SNE components. WARNING: Slow on large datasets.
    """
    if features is None:
        features = [f'data{i}' for i in range(8) if f'data{i}' in df.columns]
        if not features:
            return df

    x = df[features].fillna(0).values
    x = StandardScaler().fit_transform(x)
    
    tsne = TSNE(n_components=n_components, perplexity=perplexity, n_iter=n_iter, random_state=42)
    tsne_results = tsne.fit_transform(x)
    
    for i in range(n_components):
        df[f'tsne_{i+1}'] = tsne_results[:, i]
        
    return df

def process_dataframe(df, train_df_ref=None):
    """
    Master function to apply all feature engineering.
    """
    # 1. Heuristics
    if train_df_ref is not None:
        df = add_new_id_feature(df, train_df_ref)
    
    # 2. Frequency
    df = calculate_frequency_features(df)
    
    # 3. Payload Features
    df['rolling_volatility'] = calculate_rolling_volatility(df)
    df['hamming_dist'] = calculate_hamming_distance(df)
    df['zero_ratio'] = calculate_zero_ratio(df)
    
    # 4. Conversions
    if 'can_id' in df.columns:
         # Convert Hex string to Int (Matches Notebook logic: assumes strings are Hex)
        df['can_id_dec'] = df['can_id'].apply(lambda x: int(x, 16) if isinstance(x, str) else x)
        
    if 'dlc' in df.columns:
        df['dlc'] = df['dlc'].fillna(0).astype(int)
        
    df.fillna(0, inplace=True)
    return df
