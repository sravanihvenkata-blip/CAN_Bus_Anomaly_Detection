import pandas as pd
import re
import os
from tqdm import tqdm

def parse_can_data(file_path):
    """
    Parses a single CAN log file and returns a list of dictionaries.
    """
    can_log_pattern = re.compile(r"Timestamp:\s+([\d\.]+)\s+ID:\s+([0-9a-fA-F]+)\s+[0-9a-fA-F]+\s+DLC:\s+(\d)\s+(.*)")
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            match = can_log_pattern.match(line)
            if match:
                timestamp, can_id, dlc, payload_str = match.groups()
                payload = payload_str.strip().split()
                data.append({
                    'Timestamp': float(timestamp),
                    'ID': can_id,
                    'DLC': int(dlc),
                    'Data': ' '.join(payload)
                })
    return data

def main():
    """
    Main function to process all OTIDS txt files and save them to a parquet file.
    """
    input_dir = 'data/OTIDS'
    output_dir = 'data/processed'
    output_file = os.path.join(output_dir, 'otids_labeled.parquet')

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    all_data = []
    files_to_process = [f for f in os.listdir(input_dir) if f.endswith('.txt')]

    for file_name in tqdm(files_to_process, desc="Processing files"):
        file_path = os.path.join(input_dir, file_name)
        
        # Determine the label from the filename
        if 'Attack_free' in file_name:
            label = 'Normal'
        elif 'DoS' in file_name:
            label = 'DoS'
        elif 'Fuzzy' in file_name:
            label = 'Fuzzy'
        elif 'Impersonation' in file_name:
            label = 'Impersonation'
        else:
            continue # Skip files that don't match

        df_data = parse_can_data(file_path)
        if df_data:
            df = pd.DataFrame(df_data)
            df['Label'] = label
            all_data.append(df)

    if all_data:
        final_df = pd.concat(all_data, ignore_index=True)
        print(f"Successfully processed {len(files_to_process)} files.")
        print("Label distribution:\n", final_df['Label'].value_counts())
        
        # Save to parquet
        final_df.to_parquet(output_file)
        print(f"Consolidated data saved to {output_file}")
    else:
        print("No data was processed.")

if __name__ == '__main__':
    main()
