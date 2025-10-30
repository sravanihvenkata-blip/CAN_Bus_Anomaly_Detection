import pandas as pd
import os

def encode_labels():
    """
    Loads the processed OTIDS dataset, one-hot encodes the 'Label' column,
    and overwrites the file with the updated DataFrame.
    """
    processed_dir = 'data/processed'
    file_path = os.path.join(processed_dir, 'otids_labeled.parquet')

    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}")
        print("Please run the initial data preparation script first.")
        return

    print(f"Loading dataset from {file_path}...")
    df = pd.read_parquet(file_path)

    print("Original DataFrame columns:", df.columns.tolist())
    
    # One-hot encode the 'Label' column
    print("Performing one-hot encoding on 'Label' column...")
    dummies = pd.get_dummies(df['Label'], prefix='Label', dtype=int)
    
    # Drop the original 'Label' column and concatenate the new dummy columns
    df = pd.concat([df.drop('Label', axis=1), dummies], axis=1)

    print("New DataFrame columns:", df.columns.tolist())

    # Overwrite the original file
    print(f"Saving updated dataset back to {file_path}...")
    df.to_parquet(file_path)

    print("Dataset successfully updated with one-hot encoded labels.")

if __name__ == '__main__':
    encode_labels()
