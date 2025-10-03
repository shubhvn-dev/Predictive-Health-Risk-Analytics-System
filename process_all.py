"""
Master data processing pipeline
Run this script to process all datasets
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append('src')

from process_ahrf import process_ahrf
from process_cdc_places import process_cdc_places
from process_cms_hospitals import process_cms_hospitals
from merge_datasets import merge_all_datasets

def main():
    """Run complete data processing pipeline"""
    
    print("\n" + "=" * 60)
    print("HEALTH ANALYTICS DATA PROCESSING PIPELINE")
    print("=" * 60)
    
    # Create output directory
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    
    # Step 1: Process AHRF
    print("\n" + "=" * 60)
    print("STEP 1/4: PROCESSING AHRF DATA")
    print("=" * 60)
    try:
        ahrf_df = process_ahrf()
        print(" AHRF processing complete")
    except Exception as e:
        print(f" Error processing AHRF: {e}")
        return
    
    # Step 2: Process CDC PLACES
    print("\n" + "=" * 60)
    print("STEP 2/4: PROCESSING CDC PLACES DATA")
    print("=" * 60)
    try:
        places_df = process_cdc_places()
        print(" CDC PLACES processing complete")
    except Exception as e:
        print(f" Error processing CDC PLACES: {e}")
        return
    
    # Step 3: Process CMS Hospitals
    print("\n" + "=" * 60)
    print("STEP 3/4: PROCESSING CMS HOSPITAL DATA")
    print("=" * 60)
    try:
        hospitals_df = process_cms_hospitals()
        print(" CMS Hospital processing complete")
    except Exception as e:
        print(f" Error processing CMS: {e}")
        return
    
    # Step 4: Merge all datasets
    print("\n" + "=" * 60)
    print("STEP 4/4: MERGING ALL DATASETS")
    print("=" * 60)
    try:
        merged_df, model_df = merge_all_datasets()
        print(" Merge complete")
    except Exception as e:
        print(f" Error merging datasets: {e}")
        return
    
    # Final summary
    print("\n" + "=" * 60)
    print("PROCESSING COMPLETE")
    print("=" * 60)
    print("\nOutput files created:")
    print("  data/processed/ahrf_cleaned.csv")
    print("  data/processed/cdc_places_cleaned.csv")
    print("  data/processed/cms_hospitals_cleaned.csv")
    print("  data/processed/merged_health_data.csv")
    print("  data/processed/model_ready_data.csv")
    
if __name__ == "__main__":
    main()