import pandas as pd
import os

data_path = 'a:/Python projects/Tennis oracle/Data/Raw/2024.xlsx'
if os.path.exists(data_path):
    df = pd.read_excel(data_path)
    print(f"Columns: {df.columns.tolist()}")
    print(f"Data types:\n{df.dtypes}")
    print(f"Head:\n{df.head()}")

    # Save columns to a file for the agent to read if terminal output is truncated
    with open('columns.txt', 'w') as f:
        f.write('\n'.join(df.columns.tolist()))
else:
    print(f"File not found: {data_path}")



