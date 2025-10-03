import pandas as pd
import numpy as np
import re
from pathlib import Path

def process_ahrf():
    """Process AHRF dataset - extract key variables"""
    
    print("\n" + "=" * 60)
    print("PROCESSING AHRF DATA")
    print("=" * 60)
    
    # Load AHRF
    print("\nLoading AHRF dataset...")
    df = pd.read_csv('data/raw/ahrf2024_Feb2023.csv', encoding='latin1', low_memory=False)
    print(f"Loaded: {df.shape[0]:,} rows × {df.shape[1]:,} columns")
    
    # Find most recent year suffix
    years = []
    for col in df.columns:
        match = re.search(r'_(\d{2})$', col)
        if match:
            years.append(int(match.group(1)))
    
    if years:
        most_recent = max(years)
        year_suffix = f"_{most_recent}"
        print(f"Most recent year: 20{most_recent}")
    else:
        year_suffix = "_23"
        print(f"Using default year suffix: {year_suffix}")
    
    # Helper function to find columns
    def find_col(patterns, year_suf=year_suffix):
        """Find column matching patterns"""
        for pattern in patterns:
            # Try with year suffix
            matches = [col for col in df.columns if pattern.lower() in col.lower() 
                      and col.endswith(year_suf)]
            if matches:
                return matches[0]
            
            # Try without year suffix
            matches = [col for col in df.columns if pattern.lower() in col.lower()]
            if matches:
                return matches[0]
        return None
    
    # Define variables to extract
    print("\nSearching for key variables...")
    
    variables = {
        # Geographic (no year suffix)
        'county_fips': 'fips_st_cnty',
        'county_name': 'cnty_name',
        'state_abbr': 'st_name_abbrev',
        'rural_urban_code': find_col(['rural_urban_contnm', 'rucc']),
        
        # Physicians
        'total_physicians': find_col(['md_tot', 'total_md', 'phys_tot']),
        'pc_physicians_per_100k': find_col(['md_pc', 'pc_md', 'primary_care_md']),
        'specialists_per_100k': find_col(['md_spec', 'specialist']),
        
        # Nurses
        'total_nurses': find_col(['rn_tot', 'total_rn']),
        'nurses_per_100k': find_col(['rn_per_100', 'rn_per']),
        
        # Other providers
        'dentists_per_100k': find_col(['dentist', 'dds']),
        'mental_health_providers': find_col(['psychiatrist', 'psych', 'mh_prov']),
        
        # Facilities
        'total_hospitals': find_col(['hosp_tot', 'hospital_tot']),
        'hospital_beds_per_1000': find_col(['bed_per', 'hosp_bed']),
        'rural_health_clinics': find_col(['rhc', 'rural_health']),
        'fqhc_count': find_col(['fqhc', 'health_center']),
        
        # Population
        'total_population': find_col(['pop_tot', 'total_pop']),
        'pop_65_plus': find_col(['pop_65', 'age_65']),
        'pop_under_18': find_col(['pop_0_17', 'pop_under']),
        'pct_65_plus': find_col(['pct_65', 'percent_65']),
        
        # Socioeconomic
        'median_household_income': find_col(['median_hh_inc', 'med_inc']),
        'poverty_rate': find_col(['poverty', 'pct_pov']),
        'unemployment_rate': find_col(['unemployment', 'unemp']),
        'pct_uninsured': find_col(['uninsured', 'no_ins']),
        'pct_bachelors_plus': find_col(['bachelor', 'college']),
        
        # HPSA
        'primary_care_hpsa': find_col(['hpsa_pc', 'pc_hpsa']),
        'mental_health_hpsa': find_col(['hpsa_mh', 'mh_hpsa']),
    }
    
    # Extract found columns
    columns_mapping = {}
    for new_name, old_name in variables.items():
        if old_name and old_name in df.columns:
            columns_mapping[old_name] = new_name
            print(f"  ✓ {new_name:30s} ← {old_name}")
        else:
            print(f"  ✗ {new_name:30s} NOT FOUND")
    
    # Extract subset
    df_subset = df[list(columns_mapping.keys())].copy()
    df_subset = df_subset.rename(columns=columns_mapping)
    
    # Clean missing value codes
    print("\nCleaning missing value codes...")
    df_subset = df_subset.replace([-9, -1, -99, -999, -9999, -99999], np.nan)
    
    # Convert numeric columns
    numeric_cols = df_subset.columns.drop(['county_fips', 'county_name', 'state_abbr'])
    for col in numeric_cols:
        df_subset[col] = pd.to_numeric(df_subset[col], errors='coerce')
    
    # Data quality report
    print("\nData Quality Summary:")
    print(f"  Final shape: {df_subset.shape}")
    print(f"  Counties: {df_subset['county_fips'].nunique()}")
    
    missing_summary = (df_subset.isnull().sum() / len(df_subset) * 100).sort_values(ascending=False)
    print(f"\n  Top 10 columns by missing %:")
    for col, pct in missing_summary.head(10).items():
        print(f"    {col:30s}: {pct:5.1f}%")
    
    # Save
    output_path = 'data/processed/ahrf_cleaned.csv'
    df_subset.to_csv(output_path, index=False)
    print(f"\n Saved: {output_path}")
    
    return df_subset

if __name__ == "__main__":
    ahrf_clean = process_ahrf()