import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import logging

def setup_logging():
    """Sets up the logging configuration to log to both file and console."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler("can_train_test_eda.log"),
            logging.StreamHandler()
        ],
        force=True
    )

def load_data(base_path):
    """Loads and combines all CSV files from the specified set directory."""
    all_data = []
    logging.info(f"Starting data load from base path: {base_path}")

    for category in os.listdir(base_path):
        cat_path = os.path.join(base_path, category)
        if os.path.isdir(cat_path):
            for file_name in os.listdir(cat_path):
                if file_name.endswith('.csv'):
                    file_path = os.path.join(cat_path, file_name)
                    try:
                        df = pd.read_csv(file_path)
                        df['category'] = category
                        attack_type = file_name.split('-')[0]
                        df['attack_type'] = attack_type
                        all_data.append(df)
                        logging.info(f"Successfully loaded and processed {file_path}")
                    except Exception as e:
                        logging.error(f"Failed to load {file_path}: {e}")
    
    if not all_data:
        return None

    return pd.concat(all_data, ignore_index=True)

def main():
    """
    Main function to run the EDA for the can-train-and-test dataset.
    """
    setup_logging()
    
    try:
        # --- Setup Paths ---
        output_dir = 'reports/figures'
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            logging.info(f"Created directory: {output_dir}")
        
        base_path = 'data/raw/can-train-and-test/can-train-and-test/set_01'

        # --- Step 1: Load Dataset ---
        df = load_data(base_path)
        if df is None:
            logging.error("No data was loaded. Exiting script.")
            return

        logging.info(f'Full dataset loaded successfully. Found {len(df)} total rows.')
        df.rename(columns={'arbitration_id': 'ID', 'data_field': 'Data'}, inplace=True)

        # --- Step 2: Visualizations ---

        # Vis 1: Data Composition
        logging.info('--- Step 2.1: Generating and saving Data Composition Plot ---')
        plt.figure(figsize=(12, 8))
        sns.countplot(data=df, x='category', hue='attack')
        plt.title('Composition of Normal (0) vs. Attack (1) Frames in Each Category (Set 01)', fontsize=16)
        plt.xlabel('Category', fontsize=12)
        plt.ylabel('Number of CAN Frames', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        save_path = os.path.join(output_dir, 'ctt_composition.png')
        plt.savefig(save_path)
        plt.close()
        logging.info(f'Plot saved to {save_path}')

        # Vis 2: CAN ID Frequency
        logging.info('--- Step 2.2: Generating and saving CAN ID Frequency Plot ---')
        top_20_ids = df['ID'].value_counts().nlargest(20).index
        df_top_ids = df[df['ID'].isin(top_20_ids)]
        plt.figure(figsize=(15, 8))
        sns.countplot(y='ID', hue='attack', data=df_top_ids, order=top_20_ids)
        plt.title('CAN ID Frequency (Top 20 IDs) - Normal (0) vs. Attack (1)')
        plt.xlabel('Count')
        plt.ylabel('CAN ID')
        plt.tight_layout()
        save_path = os.path.join(output_dir, 'ctt_id_frequency.png')
        plt.savefig(save_path)
        plt.close()
        logging.info(f'Plot saved to {save_path}')

        # Vis 3: IAT
        logging.info('--- Step 2.3: Generating and saving IAT Plot ---')
        df_iat = df.sort_values(by='timestamp').reset_index(drop=True)
        df_iat['IAT'] = df_iat.groupby('ID')['timestamp'].diff()
        top_5_ids = df_iat['ID'].value_counts().nlargest(5).index
        df_top5_iat = df_iat[df_iat['ID'].isin(top_5_ids)]
        plt.figure(figsize=(15, 8))
        sns.boxplot(x='ID', y='IAT', hue='attack', data=df_top5_iat, order=top_5_ids, showfliers=False)
        plt.title('Inter-Arrival Time (IAT) Distribution - Normal (0) vs. Attack (1)')
        plt.xlabel('CAN ID')
        plt.ylabel('IAT (seconds)')
        plt.tight_layout()
        save_path = os.path.join(output_dir, 'ctt_iat_boxplot.png')
        plt.savefig(save_path)
        plt.close()
        logging.info(f'Plot saved to {save_path}')

        logging.info("EDA script for can-train-and-test dataset finished successfully.")

    except Exception as e:
        logging.exception(f"An unexpected error occurred: {e}")

if __name__ == '__main__':
    main()
