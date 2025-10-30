import pandas as pd
import os

def add_attack_column():
    """
    Adds a binary 'attack' column (1 for attack, 0 for normal) to the dataset.
    """
    file_path = 'data/processed/otids_labeled.parquet'

    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}")
        return

    print(f"Loading dataset from {file_path}...")
    df = pd.read_parquet(file_path)

    if 'attack' in df.columns:
        print("The 'attack' column already exists.")
        return

    print("Adding binary 'attack' column...")
    # 1 if the label is anything other than 'Normal', else 0
    df['attack'] = df['Label'].apply(lambda x: 0 if x == 'Normal' else 1)

    print(f"Saving updated dataset back to {file_path}...")
    df.to_parquet(file_path)

    print("Dataset successfully updated with the new 'attack' column.")
    print("\nValue counts for the new 'attack' column:")
    print(df['attack'].value_counts())

if __name__ == '__main__':
    add_attack_column()
