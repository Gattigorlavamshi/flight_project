import pandas as pd
import numpy as np

def inspect_flight_data(flight_path):
    print("Loading data...")
    df = pd.read_csv(flight_path, low_memory=False, nrows=1000)  # Load first 1000 rows
    
    print(f"\n{'='*60}")
    print(f"DATASET OVERVIEW")
    print(f"{'='*60}")
    print(f"Shape: {df.shape}")
    
    print(f"\n{'='*60}")
    print(f"COLUMN NAMES")
    print(f"{'='*60}")
    for idx, col in enumerate(df.columns, 1):
        print(f"{idx:3d}. {col}")
    
    print(f"\n{'='*60}")
    print(f"FIRST 3 ROWS")
    print(f"{'='*60}")
    print(df.head(3))
    
    return df

if __name__ == "__main__":
    df = inspect_flight_data('flight_data.csv')