import pandas as pd
import os

def revert_one_hot_encoding():
    """
    Loads the processed OTIDS dataset, reverts the one-hot encoded 'Label_*'
    columns back to a single 'Label' column, and overwrites the file.
    """
    file_path = 'data/processed/otids_labeled.parquet'

    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}")
        return

    print(f"Loading dataset from {file_path}...")
    df = pd.read_parquet(file_path)

    print("Original columns:", df.columns.tolist())

    label_cols = [col for col in df.columns if col.startswith('Label_')]
    if not label_cols:
        print("No one-hot encoded 'Label_*' columns found. Dataset is likely already in the correct format.")
        return

    print(f"Reverting one-hot encoding from columns: {label_cols}")
    
    # Reconstruct the 'Label' column
    df['Label'] = df[label_cols].idxmax(axis=1).str.replace('Label_', '')
    
    # Drop the one-hot encoded columns
    df = df.drop(columns=label_cols)

    print("New columns:", df.columns.tolist())

    print(f"Saving reverted dataset back to {file_path}...")
    df.to_parquet(file_path)

    print("Dataset successfully reverted to a single 'Label' column.")

if __name__ == '__main__':
    revert_one_hot_encoding()
