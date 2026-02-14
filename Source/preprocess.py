import pandas as pd
import glob
import os

def consolidate_data(raw_dir, output_file):
    all_files = glob.glob(os.path.join(raw_dir, "*.xlsx"))
    dfs = []
    
    print(f"Found {len(all_files)} files to process.")
    
    for file in all_files:
        try:
            df = pd.read_excel(file)
            # Standardize column names to avoid mismatches due to whitespace
            df.columns = [c.strip() for c in df.columns]
            dfs.append(df)
            print(f"Loaded {os.path.basename(file)} - {len(df)} rows")
        except Exception as e:
            print(f"Error loading {file}: {e}")
            
    if not dfs:
        print("No data found.")
        return

    # Concatenate all dataframes
    consolidated_df = pd.concat(dfs, ignore_index=True)
    
    # Ensure Date is datetime
    consolidated_df['Date'] = pd.to_datetime(consolidated_df['Date'], errors='coerce')
    
    # Drop duplicates based on Date, Winner, and Loser
    # Some files might have slightly different columns, so we keep the first occurrence
    initial_len = len(consolidated_df)
    consolidated_df = consolidated_df.drop_duplicates(subset=['Date', 'Winner', 'Loser'], keep='first')
    
    print(f"Consolidated data: {initial_len} -> {len(consolidated_df)} rows after dropping duplicates.")
    
    # Basic cleaning: remove rows where critical data is missing
    consolidated_df = consolidated_df.dropna(subset=['Winner', 'Loser', 'Date'])
    
    # Sort by date for time-series features later
    consolidated_df = consolidated_df.sort_values('Date')
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    consolidated_df.to_csv(output_file, index=False)
    print(f"Saved consolidated data to {output_file}")

if __name__ == "__main__":
    RAW_DIR = 'a:/Python projects/Tennis oracle/Data/Raw'
    OUTPUT_FILE = 'a:/Python projects/Tennis oracle/Data/processed/consolidated_data.csv'
    consolidate_data(RAW_DIR, OUTPUT_FILE)
