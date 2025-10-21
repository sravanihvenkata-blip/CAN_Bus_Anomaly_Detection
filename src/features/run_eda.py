import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import Counter
import os
import logging

def setup_logging():
    """Sets up the logging configuration to log to both file and console."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler("eda_script.log"),
            logging.StreamHandler()
        ],
        force=True  # Force re-configuration, useful in some environments
    )

def main():
    """
    Main function to run the EDA script.
    """
    setup_logging()
    
    try:
        # --- Create output directory ---
        output_dir = 'reports/figures'
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            logging.info(f"Created directory: {output_dir}")

        # --- Step 1: Load Dataset ---
        logging.info('--- Step 1: Loading dataset ---')
        file_path = 'data/processed/otids_labeled.parquet'
        df = pd.read_parquet(file_path)
        logging.info(f'Dataset loaded successfully. Found {len(df)} rows.')

        # --- Step 2: Display Info & Distributions ---
        logging.info('--- Step 2: Displaying Info & Distributions ---')
        logging.info(f'Label Distribution:\n{df["Label"].value_counts().to_string()}')

        # --- Step 3: Visualizations ---
        
        # Vis 1: CAN ID Frequency
        logging.info('--- Step 3.1: Generating and saving CAN ID Frequency Plot ---')
        top_20_ids = df['ID'].value_counts().nlargest(20).index
        df_top_ids = df[df['ID'].isin(top_20_ids)]
        plt.figure(figsize=(15, 8))
        sns.countplot(y='ID', hue='Label', data=df_top_ids, order=top_20_ids)
        plt.title('CAN ID Frequency Distribution (Top 20 IDs)')
        plt.xlabel('Count')
        plt.ylabel('CAN ID')
        plt.tight_layout()
        save_path = os.path.join(output_dir, 'eda_id_frequency.png')
        plt.savefig(save_path)
        plt.close()
        logging.info(f'Plot saved to {save_path}')

        # Vis 2: IAT
        logging.info('--- Step 3.2: Generating and saving IAT Plot ---')
        df_iat = df.sort_values(by='Timestamp').reset_index(drop=True)
        df_iat['IAT'] = df_iat.groupby('ID')['Timestamp'].diff()
        top_5_ids = df_iat['ID'].value_counts().nlargest(5).index
        df_top5_iat = df_iat[df_iat['ID'].isin(top_5_ids)]
        plt.figure(figsize=(15, 8))
        sns.boxplot(x='ID', y='IAT', hue='Label', data=df_top5_iat, order=top_5_ids, showfliers=False)
        plt.title('Inter-Arrival Time (IAT) Distribution for Top 5 CAN IDs')
        plt.xlabel('CAN ID')
        plt.ylabel('IAT (seconds)')
        plt.tight_layout()
        save_path = os.path.join(output_dir, 'eda_iat_boxplot.png')
        plt.savefig(save_path)
        plt.close()
        logging.info(f'Plot saved to {save_path}')

        # Vis 3: Payload Entropy
        logging.info('--- Step 3.3: Generating and saving Payload Entropy Plot ---')
        def calculate_entropy(payload_str):
            byte_list = str(payload_str).split()
            if not byte_list:
                return 0
            counts = Counter(byte_list)
            total_bytes = len(byte_list)
            entropy = -sum((count / total_bytes) * np.log2(count / total_bytes) for count in counts.values())
            return entropy
        df_sample = df.sample(n=500000, random_state=42)
        df_sample['Entropy'] = df_sample['Data'].apply(calculate_entropy)
        plt.figure(figsize=(12, 7))
        sns.violinplot(x='Label', y='Entropy', data=df_sample)
        plt.title('Payload Entropy Distribution by Label (on a 500k sample)')
        plt.xlabel('Label')
        plt.ylabel('Shannon Entropy')
        plt.tight_layout()
        save_path = os.path.join(output_dir, 'eda_entropy_violinplot.png')
        plt.savefig(save_path)
        plt.close()
        logging.info(f'Plot saved to {save_path}')

        # Vis 4: Heatmap
        logging.info('--- Step 3.4: Generating and saving CAN ID Sequence Heatmap ---')
        normal_df = df[df['Label'] == 'Normal'].copy()
        top_15_normal_ids = normal_df['ID'].value_counts().nlargest(15).index
        normal_df_top15 = normal_df[normal_df['ID'].isin(top_15_normal_ids)]
        normal_df_top15['next_ID'] = normal_df_top15['ID'].shift(-1)
        co_occurrence_matrix = pd.crosstab(normal_df_top15['ID'], normal_df_top15['next_ID'])
        plt.figure(figsize=(12, 10))
        sns.heatmap(co_occurrence_matrix, cmap='hot', annot=False)
        plt.title('CAN ID Sequence Heatmap (Normal Traffic - Top 15 IDs)')
        plt.xlabel('Next CAN ID')
        plt.ylabel('Current CAN ID')
        plt.tight_layout()
        save_path = os.path.join(output_dir, 'eda_id_sequence_heatmap.png')
        plt.savefig(save_path)
        plt.close()
        logging.info(f'Plot saved to {save_path}')

        # Vis 5: Detailed Count
        logging.info('--- Step 3.5: Generating and saving Detailed Frame Count Plot ---')
        plt.figure(figsize=(10, 7))
        ax = sns.countplot(x='Label', data=df, order=df['Label'].value_counts().index, palette='viridis')
        plt.title('Total Count of Frames by Label (OTIDS Dataset)', fontsize=16)
        plt.xlabel('Label', fontsize=12)
        plt.ylabel('Number of Frames', fontsize=12)
        plt.xticks(rotation=0)
        for p in ax.patches:
            ax.annotate(f'{p.get_height():,}',
                        (p.get_x() + p.get_width() / 2., p.get_height()),
                        ha='center', va='center',
                        xytext=(0, 9),
                        textcoords='offset points')
        plt.tight_layout()
        save_path = os.path.join(output_dir, 'eda_detailed_label_count.png')
        plt.savefig(save_path)
        plt.close()
        logging.info(f'Plot saved to {save_path}')

        logging.info("EDA script finished successfully.")

    except FileNotFoundError as e:
        logging.error(f"ERROR: Dataset file not found. {e}")
    except Exception as e:
        logging.exception(f"An unexpected error occurred: {e}")

if __name__ == '__main__':
    main()