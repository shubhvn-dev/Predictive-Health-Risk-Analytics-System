import pandas as pd
import numpy as np
from fuzzywuzzy import fuzz
from fuzzywuzzy import process

def standardize_fips(fips):
    """Standardize FIPS codes to 5-digit string"""
    if pd.isna(fips):
        return None
    fips_str = str(int(float(fips))).zfill(5)
    return fips_str

def merge_all_datasets():
    """Merge AHRF, CDC PLACES, and CMS hospital data"""
    
    print("\n" + "=" * 60)
    print("MERGING ALL DATASETS")
    print("=" * 60)
    
    # 1. Load cleaned datasets
    print("\n1. Loading cleaned datasets...")
    
    ahrf = pd.read_csv('data/processed/ahrf_cleaned.csv')
    print(f"   AHRF: {ahrf.shape}")
    
    places = pd.read_csv('data/processed/cdc_places_cleaned.csv')
    print(f"   CDC PLACES: {places.shape}")
    
    hospitals = pd.read_csv('data/processed/cms_hospitals_cleaned.csv')
    print(f"   CMS Hospitals: {hospitals.shape}")
    
    # 2. Standardize FIPS codes
    print("\n2. Standardizing FIPS codes...")
    
    ahrf['county_fips'] = ahrf['county_fips'].apply(standardize_fips)
    places['county_fips'] = places['county_fips'].apply(standardize_fips)
    
    # 3. Merge AHRF and CDC PLACES on county FIPS
    print("\n3. Merging AHRF + CDC PLACES...")
    
    df_merged = ahrf.merge(
        places,
        on='county_fips',
        how='left',
        suffixes=('', '_places')
    )
    
    print(f"   Merged shape: {df_merged.shape}")
    print(f"   Counties matched: {df_merged['county_fips'].notna().sum():,}")
    
    # 4. Aggregate hospital data to county level
    print("\n4. Aggregating hospital data to county level...")
    
    # Extract county FIPS from hospital zip codes or county names
    # This requires geocoding - for now, we'll skip hospital-to-county mapping
    # In a full implementation, you'd use a ZIP-to-FIPS crosswalk
    
    print("   Note: Hospital-to-county mapping requires ZIP-to-FIPS crosswalk")
    print("   Skipping for now - can be added later")
    
    # 5. Handle missing values
    print("\n5. Handling missing values...")
    
    # Fill missing numeric values with median (by state)
    numeric_cols = df_merged.select_dtypes(include=[np.number]).columns
    
    for col in numeric_cols:
        if df_merged[col].isnull().sum() > 0:
            # Fill with state median, then national median
            df_merged[col] = df_merged.groupby('state_abbr')[col].transform(
                lambda x: x.fillna(x.median())
            )
            df_merged[col] = df_merged[col].fillna(df_merged[col].median())
    
    # 6. Feature engineering
    print("\n6. Creating derived features...")
    
    # Healthcare access composite score
    if all(col in df_merged.columns for col in ['pc_physicians_per_100k', 'hospital_beds_per_1000']):
        df_merged['healthcare_access_score'] = (
            df_merged['pc_physicians_per_100k'] / 100 +
            df_merged['hospital_beds_per_1000']
        )
    
    # Health risk composite score
    health_cols = ['diabetes_pct', 'obesity_pct', 'smoking_pct']
    if all(col in df_merged.columns for col in health_cols):
        df_merged['health_risk_score'] = df_merged[health_cols].mean(axis=1)
    
    # Socioeconomic disadvantage index
    if all(col in df_merged.columns for col in ['poverty_rate', 'pct_uninsured', 'unemployment_rate']):
        df_merged['socioeconomic_disadvantage'] = (
            df_merged['poverty_rate'] +
            df_merged['pct_uninsured'] +
            df_merged['unemployment_rate']
        ) / 3
    
    # 7. Data quality final check
    print("\n7. Final data quality check...")
    
    print(f"   Final shape: {df_merged.shape}")
    print(f"   Total counties: {df_merged['county_fips'].nunique():,}")
    
    missing_summary = (df_merged.isnull().sum() / len(df_merged) * 100).sort_values(ascending=False)
    print(f"\n   Top 10 columns by missing %:")
    for col, pct in missing_summary.head(10).items():
        print(f"     {col:35s}: {pct:5.1f}%")
    
    # 8. Save merged dataset
    output_path = 'data/processed/merged_health_data.csv'
    df_merged.to_csv(output_path, index=False)
    print(f"\n Saved: {output_path}")
    
    # 9. Create model-ready dataset (drop columns with >50% missing)
    print("\n9. Creating model-ready dataset...")
    
    high_missing = missing_summary[missing_summary > 50].index
    df_model_ready = df_merged.drop(columns=high_missing)
    
    # Drop non-numeric identifier columns
    id_cols = ['county_fips', 'county_name', 'state_abbr']
    
    print(f"   Model-ready shape: {df_model_ready.shape}")
    print(f"   Dropped {len(high_missing)} high-missing columns")
    
    model_output = 'data/processed/model_ready_data.csv'
    df_model_ready.to_csv(model_output, index=False)
    print(f" Saved: {model_output}")
    
    return df_merged, df_model_ready

if __name__ == "__main__":
    merged_df, model_df = merge_all_datasets()