import pandas as pd
import numpy as np

def fix_cdc_places():
    """Fix CDC PLACES data if county FIPS is missing"""
    
    print("Analyzing CDC PLACES structure...")
    
    df = pd.read_csv('data/raw/cdc_places_county_2024.csv', low_memory=False)
    
    print(f"\nShape: {df.shape}")
    print(f"\nColumns:")
    for i, col in enumerate(df.columns, 1):
        print(f"  {i:2d}. {col}")
    
    print(f"\nFirst 3 rows:")
    print(df.head(3))
    
    print(f"\nData types:")
    print(df.dtypes)
    
    # Check for FIPS-like columns
    print(f"\nSearching for FIPS-related columns...")
    fips_candidates = [col for col in df.columns if 'fips' in col.lower() or 
                       'code' in col.lower() or 'id' in col.lower()]
    
    if fips_candidates:
        print(f"Potential FIPS columns: {fips_candidates}")
        for col in fips_candidates:
            print(f"\n{col} sample values:")
            print(df[col].head(10))
    else:
        print("No obvious FIPS column found")
        
        # Try to extract from LocationName
        if 'LocationName' in df.columns:
            print("\nLocationName samples:")
            print(df['LocationName'].head(20))
    
    # Check unique locations
    if 'LocationName' in df.columns:
        print(f"\nNumber of unique locations: {df['LocationName'].nunique()}")
        
    return df

if __name__ == "__main__":
    df = fix_cdc_places()