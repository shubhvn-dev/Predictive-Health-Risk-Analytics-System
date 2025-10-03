import pandas as pd
import numpy as np

def process_cdc_places():
    """Process CDC PLACES data - pivot from long to wide format"""
    
    print("\n" + "=" * 60)
    print("PROCESSING CDC PLACES DATA")
    print("=" * 60)
    
    # Load data
    print("\nLoading CDC PLACES data...")
    df = pd.read_csv('data/raw/cdc_places_county_2024.csv', low_memory=False)
    print(f"Loaded: {df.shape[0]:,} rows × {df.shape[1]:,} columns")
    
    # Rename columns for clarity
    df = df.rename(columns={
        'LocationID': 'county_fips',
        'LocationName': 'county_name',
        'StateAbbr': 'state_abbr',
        'Year': 'year',
        'Measure': 'measure',
        'Data_Value': 'value',
        'TotalPopulation': 'population'
    })
    
    print(f"\nColumns mapped:")
    print(f"  LocationID → county_fips")
    print(f"  LocationName → county_name")
    print(f"  StateAbbr → state_abbr")
    
    # Convert county_fips to 5-digit string
    df['county_fips'] = df['county_fips'].astype(str).str.zfill(5)
    
    # Filter to most recent year
    latest_year = df['year'].max()
    print(f"\nFiltering to year: {latest_year}")
    df = df[df['year'] == latest_year].copy()
    print(f"Records after year filter: {len(df):,}")
    
    # Filter to age-adjusted prevalence (most consistent measure)
    print("\nFiltering to Age-Adjusted Prevalence measures...")
    df = df[df['DataValueTypeID'] == 'AgeAdjPrv'].copy()
    print(f"Records after filter: {len(df):,}")
    
    # Check for duplicates
    print("\nChecking for duplicate measures per county...")
    dup_check = df.groupby(['county_fips', 'measure']).size()
    duplicates = dup_check[dup_check > 1]
    
    if len(duplicates) > 0:
        print(f"  ⚠️  Found {len(duplicates)} county-measure combinations with duplicates")
        print(f"\n  Resolving duplicates by averaging values...")
        df = df.groupby(['county_fips', 'state_abbr', 'county_name', 'measure'], 
                       as_index=False).agg({
            'value': 'mean',
            'population': 'first'
        })
        print(f"  After deduplication: {len(df):,} records")
    else:
        print("  ✓ No duplicates found")
    
    # Select key measures using Short_Question_Text for easier matching
    # First, let's see what measures we have
    print(f"\nAvailable measures: {df['measure'].nunique()}")
    
    # Define key health measures to extract
    key_measures = {
        'Arthritis among adults aged >=18 years': 'arthritis_pct',
        'High blood pressure among adults aged >=18 years': 'hypertension_pct',
        'Diagnosed diabetes among adults aged >=18 years': 'diabetes_pct',
        'Current asthma among adults aged >=18 years': 'asthma_pct',
        'Coronary heart disease among adults aged >=18 years': 'heart_disease_pct',
        'Chronic obstructive pulmonary disease among adults aged >=18 years': 'copd_pct',
        'Obesity among adults aged >=18 years': 'obesity_pct',
        'Current smoking among adults aged >=18 years': 'smoking_pct',
        'No leisure-time physical activity among adults aged >=18 years': 'no_exercise_pct',
        'Binge drinking among adults aged >=18 years': 'binge_drinking_pct',
        'Sleeping less than 7 hours among adults aged >=18 years': 'poor_sleep_pct',
        'Mental health not good for >=14 days among adults aged >=18 years': 'poor_mental_health_pct',
        'Physical health not good for >=14 days among adults aged >=18 years': 'poor_physical_health_pct',
        'Visits to doctor for routine checkup within the past year among adults aged >=18 years': 'annual_checkup_pct',
        'Taking medicine for high blood pressure control among adults aged >=18 years with high blood pressure': 'bp_medication_pct'
    }
    
    # Check which measures exist
    available_measures = set(df['measure'].unique())
    measures_to_use = {}
    
    for long_name, short_name in key_measures.items():
        if long_name in available_measures:
            measures_to_use[long_name] = short_name
    
    print(f"\nMatched {len(measures_to_use)} out of {len(key_measures)} target measures")
    
    if len(measures_to_use) == 0:
        print("\n⚠️  No exact matches found. Showing available measures:")
        for m in sorted(available_measures)[:15]:
            print(f"  - {m}")
        print("  ...")
        
        # Use top 15 most common measures
        print("\n  Using top 15 most common measures instead...")
        top_measures = df['measure'].value_counts().head(15).index
        measures_to_use = {m: m.lower().replace(' ', '_').replace(',', '')[:40] 
                          for m in top_measures}
    
    # Filter to selected measures
    df_filtered = df[df['measure'].isin(measures_to_use.keys())].copy()
    print(f"\nFiltered to {len(df_filtered):,} records with {len(measures_to_use)} measures")
    
    # Create short measure names
    df_filtered['measure_short'] = df_filtered['measure'].map(measures_to_use)
    
    # Convert value to numeric
    df_filtered['value'] = pd.to_numeric(df_filtered['value'], errors='coerce')
    df_filtered['population'] = pd.to_numeric(df_filtered['population'], errors='coerce')
    
    # Remove any rows with null values in key columns
    df_filtered = df_filtered.dropna(subset=['county_fips', 'measure_short', 'value'])
    
    print(f"Records after removing nulls: {len(df_filtered):,}")
    
    # Final duplicate check before pivoting
    final_dup_check = df_filtered.groupby(['county_fips', 'measure_short']).size()
    final_duplicates = final_dup_check[final_dup_check > 1]
    
    if len(final_duplicates) > 0:
        print(f"\n⚠️  Still have {len(final_duplicates)} duplicates. Aggregating...")
        df_filtered = df_filtered.groupby(['county_fips', 'state_abbr', 'county_name', 
                                           'measure_short'], as_index=False).agg({
            'value': 'mean',
            'population': 'first'
        })
    
    # Pivot to wide format
    print("\nPivoting to wide format...")
    
    try:
        df_wide = df_filtered.pivot(
            index=['county_fips', 'county_name', 'state_abbr', 'population'],
            columns='measure_short',
            values='value'
        ).reset_index()
        
        # Flatten column names
        df_wide.columns.name = None
        
        print(f"✓ Pivoted successfully!")
        print(f"  Shape: {df_wide.shape}")
        print(f"  Counties: {len(df_wide):,}")
        print(f"  Health measures: {len(measures_to_use)}")
        
    except Exception as e:
        print(f"\n❌ Pivot failed: {e}")
        print("\nDiagnosing issue...")
        
        # Check what's causing the problem
        problem_counties = df_filtered.groupby(['county_fips', 'measure_short']).size()
        problem_counties = problem_counties[problem_counties > 1]
        
        if len(problem_counties) > 0:
            print(f"Found {len(problem_counties)} problematic combinations:")
            print(problem_counties.head(10))
        
        return None
    
    # Convert measure columns to numeric
    measure_cols = [col for col in df_wide.columns 
                   if col not in ['county_fips', 'county_name', 'state_abbr', 'population']]
    
    for col in measure_cols:
        df_wide[col] = pd.to_numeric(df_wide[col], errors='coerce')
    
    # Data quality report
    print("\nData Quality Summary:")
    missing_summary = (df_wide[measure_cols].isnull().sum() / len(df_wide) * 100).sort_values(ascending=False)
    print(f"\n  Top 10 columns by missing %:")
    for col, pct in missing_summary.head(10).items():
        print(f"    {col:40s}: {pct:5.1f}%")
    
    print(f"\n  Summary:")
    print(f"    Counties: {len(df_wide):,}")
    print(f"    Health measures: {len(measure_cols)}")
    print(f"    Average completeness: {100 - missing_summary.mean():.1f}%")
    
    # Sample statistics
    print(f"\n  Sample values (first county):")
    for col in measure_cols[:5]:
        val = df_wide[col].iloc[0]
        print(f"    {col:40s}: {val:.1f}%" if pd.notna(val) else f"    {col:40s}: Missing")
    
    # Save
    output_path = 'data/processed/cdc_places_cleaned.csv'
    df_wide.to_csv(output_path, index=False)
    print(f"\n Saved: {output_path}")
    
    return df_wide

if __name__ == "__main__":
    places_clean = process_cdc_places()