"""
Train predictive model for health risk assessment
Includes model training, evaluation, and artifact saving
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import xgboost as xgb
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, roc_curve
from sklearn.feature_selection import VarianceThreshold
import joblib
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

def train_model():
    """Train health risk prediction model"""
    
    print("\n" + "=" * 60)
    print("TRAINING HEALTH RISK PREDICTION MODEL")
    print("=" * 60)
    
    # Load model-ready data
    print("\n1. Loading data...")
    df = pd.read_csv('data/processed/merged_health_data.csv')
    print(f"   Loaded: {df.shape}")
    print(f"   Columns: {df.columns.tolist()}")
    
    # Define target variable based on health risk
    print("\n2. Creating target variable...")
    
    # Check if we have hospital readmission data
    if 'high_readmission' in df.columns and df['high_readmission'].notna().sum() > 100:
        target_col = 'high_readmission'
        print(f"   Using hospital readmission as target")
    else:
        # Create synthetic target based on community health risk factors
        print("   Creating health risk score from community indicators...")
        
        # Look for health-related columns using flexible matching
        all_cols = df.columns.tolist()
        
        health_keywords = [
            'diabetes', 'disease', 'asthma', 'arthritis', 'depression',
            'disability', 'smoking', 'obesity', 'pressure', 'cholesterol',
            'copd', 'kidney', 'drinking', 'exercise', 'sleep', 'mental_health', 'physical_health'
        ]
        
        available_factors = []
        for col in all_cols:
            col_lower = col.lower()
            if any(keyword in col_lower for keyword in health_keywords):
                # Exclude columns that are identifiers or non-health metrics
                if not any(exclude in col_lower for exclude in ['fips', '_name', 'abbr', '_code', 'total_pop', 'physicians', 'hospital_beds', 'provider', 'clinic']):
                    available_factors.append(col)
        
        if len(available_factors) < 3:
            print(f"    Insufficient health indicators. Found: {available_factors}")
            print(f"\n   Trying numeric columns as backup...")
            
            # Use numeric columns
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            exclude_patterns = ['fips', 'population', 'total_pop', 'physicians', 'beds', 'unemployment', 'income', 'poverty', 'rural_urban']
            available_factors = [col for col in numeric_cols 
                               if not any(pattern in col.lower() for pattern in exclude_patterns)]
            
            if len(available_factors) < 3:
                print(f"    Still insufficient features")
                return None, None, None, None, None
        
        print(f"   Using {len(available_factors)} health indicators:")
        for i, factor in enumerate(available_factors[:20]):
            print(f"     {i+1}. {factor}")
        if len(available_factors) > 20:
            print(f"     ... and {len(available_factors) - 20} more")
        
        # Calculate composite risk score
        df['risk_score'] = df[available_factors].mean(axis=1)
        
        # Remove rows with missing risk score
        valid_risk = df['risk_score'].notna()
        print(f"   Rows with valid risk score: {valid_risk.sum():,} / {len(df):,}")
        
        if valid_risk.sum() < 100:
            print(f"    Too few valid samples: {valid_risk.sum()}")
            return None, None, None, None, None
        
        # Filter to valid rows
        df = df[valid_risk].copy()
        
        # Create binary target (above median = high risk)
        risk_median = df['risk_score'].median()
        df['high_risk'] = (df['risk_score'] > risk_median).astype(int)
        target_col = 'high_risk'
        
        print(f"   Risk score range: {df['risk_score'].min():.2f} - {df['risk_score'].max():.2f}")
        print(f"   Risk score median: {risk_median:.2f}")
    
    print(f"   Target variable: {target_col}")
    print(f"   Positive class (High Risk): {df[target_col].sum():,} ({df[target_col].mean()*100:.1f}%)")
    print(f"   Negative class (Low Risk): {(df[target_col] == 0).sum():,} ({(df[target_col] == 0).mean()*100:.1f}%)")
    
    # Select features
    print("\n3. Selecting features...")
    
    # Exclude identifiers and target
    exclude_cols = [
        'county_fips', 'county_name', 'county_name_places', 'state_abbr', 'state_abbr_places', 'state', 
        target_col, 'risk_score', 'high_risk', 'high_readmission',
        'facility_id', 'facility_name', 'address', 'city/town', 
        'zip_code', 'county/parish', 'geolocation', 'population'
    ]
    
    # Get numeric columns only
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    feature_cols = [col for col in numeric_cols if col not in exclude_cols]
    
    print(f"   Features selected: {len(feature_cols)}")
    print(f"   Features: {feature_cols[:15]}...")
    
    # Prepare data
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    
    print(f"   Final dataset: {len(X):,} samples × {len(feature_cols)} features")
    
    # Handle missing values in features
    print("\n4. Handling missing values...")
    missing_before = X.isnull().sum().sum()
    
    # Fill with median
    X = X.fillna(X.median())
    
    # If still missing, fill with 0
    X = X.fillna(0)
    
    missing_after = X.isnull().sum().sum()
    print(f"   Missing values: {missing_before:,} → {missing_after:,}")
    
    # Remove features with zero variance
    print("\n5. Removing zero-variance features...")
    selector = VarianceThreshold(threshold=0)
    X_filtered = selector.fit_transform(X)
    feature_mask = selector.get_support()
    feature_cols_filtered = [feature_cols[i] for i in range(len(feature_cols)) if feature_mask[i]]
    
    X = pd.DataFrame(X_filtered, columns=feature_cols_filtered, index=X.index)
    
    print(f"   Features after filtering: {len(feature_cols_filtered)}")
    
    if len(feature_cols_filtered) < 3:
        print(f"    Too few features remaining: {feature_cols_filtered}")
        return None, None, None, None, None
    
    # Train-test split
    print("\n6. Splitting data (80/20 train/test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   Train: {len(X_train):,} samples")
    print(f"   Test:  {len(X_test):,} samples")
    
    # Check class balance
    print(f"\n   Train class distribution:")
    print(f"     Class 0 (Low Risk):  {(y_train == 0).sum():,} ({(y_train == 0).mean()*100:.1f}%)")
    print(f"     Class 1 (High Risk): {(y_train == 1).sum():,} ({(y_train == 1).mean()*100:.1f}%)")
    
    # Scale features
    print("\n7. Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrame for feature names
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
    
    # Train multiple models
    print("\n8. Training models...")
    print("   This may take several minutes...\n")
    
    models = {
        'Random Forest': RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=20,
            min_samples_leaf=10,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        ),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            min_samples_split=20,
            random_state=42
        ),
        'XGBoost': xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            eval_metric='logloss',
            scale_pos_weight=len(y_train[y_train==0]) / len(y_train[y_train==1])
        )
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"   Training {name}...")
        
        # Train
        model.fit(X_train_scaled, y_train)
        
        # Predictions
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        # Metrics
        accuracy = (y_pred == y_test).mean()
        auc_roc = roc_auc_score(y_test, y_pred_proba)
        
        # Cross-validation score
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='roc_auc', n_jobs=-1)
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()
        
        print(f"     Accuracy:        {accuracy:.3f}")
        print(f"     AUC-ROC:         {auc_roc:.3f}")
        print(f"     CV AUC (5-fold): {cv_mean:.3f} (+/- {cv_std:.3f})")
        
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'auc_roc': auc_roc,
            'cv_auc': cv_mean,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
    
    # Select best model
    best_model_name = max(results, key=lambda x: results[x]['auc_roc'])
    best_model = results[best_model_name]['model']
    
    print(f"\n Best model: {best_model_name}")
    print(f"   AUC-ROC: {results[best_model_name]['auc_roc']:.3f}")
    
    # Detailed evaluation
    print("\n9. Detailed evaluation of best model...")
    y_pred = results[best_model_name]['predictions']
    y_pred_proba = results[best_model_name]['probabilities']
    
    print("\n   Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Low Risk', 'High Risk']))
    
    print("\n   Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"                Predicted")
    print(f"                Low   High")
    print(f"   Actual Low   {cm[0,0]:4d}  {cm[0,1]:4d}")
    print(f"   Actual High  {cm[1,0]:4d}  {cm[1,1]:4d}")
    
    # Feature importance
    print("\n10. Feature importance (Top 15)...")
    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
        feature_importance_df = pd.DataFrame({
            'feature': feature_cols_filtered,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        print(feature_importance_df.head(15).to_string(index=False))
    
    # Save model and preprocessors
    print("\n11. Saving model artifacts...")
    
    Path("models").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)
    
    joblib.dump(best_model, 'models/best_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(feature_cols_filtered, 'models/feature_names.pkl')
    
    print("   ✓ Saved: models/best_model.pkl")
    print("   ✓ Saved: models/scaler.pkl")
    print("   ✓ Saved: models/feature_names.pkl")
    
    # Save test data for SHAP analysis
    X_test_scaled.to_csv('models/X_test.csv', index=False)
    y_test.to_csv('models/y_test.csv', index=False)
    
    print("   ✓ Saved: models/X_test.csv")
    print("   ✓ Saved: models/y_test.csv")
    
    # Save predictions with county information
    print("\n12. Saving predictions...")
    
    # Get original county identifiers
    test_indices = y_test.index
    predictions_df = pd.DataFrame({
        'actual': y_test.values,
        'predicted': y_pred,
        'probability': y_pred_proba,
        'risk_category': ['High Risk' if p == 1 else 'Low Risk' for p in y_pred]
    }, index=test_indices)
    
    # Add county information if available
    if 'county_fips' in df.columns:
        predictions_df['county_fips'] = df.loc[test_indices, 'county_fips'].values
    if 'county_name' in df.columns:
        predictions_df['county_name'] = df.loc[test_indices, 'county_name'].values
    if 'state_abbr' in df.columns:
        predictions_df['state_abbr'] = df.loc[test_indices, 'state_abbr'].values
    
    predictions_df.to_csv('outputs/predictions.csv', index=False)
    print("   ✓ Saved: outputs/predictions.csv")
    
    # Create visualization: ROC Curve
    print("\n13. Creating visualizations...")
    
    plt.figure(figsize=(10, 6))
    
    for name, result in results.items():
        fpr, tpr, _ = roc_curve(y_test, result['probabilities'])
        auc = result['auc_roc']
        plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})', linewidth=2)
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('outputs/roc_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("   ✓ Saved: outputs/roc_curves.png")
    
    # Confusion Matrix Heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Low Risk', 'High Risk'],
                yticklabels=['Low Risk', 'High Risk'])
    plt.ylabel('Actual', fontsize=12)
    plt.xlabel('Predicted', fontsize=12)
    plt.title(f'Confusion Matrix - {best_model_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('outputs/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("   ✓ Saved: outputs/confusion_matrix.png")
    
    # Feature Importance Plot
    if hasattr(best_model, 'feature_importances_'):
        plt.figure(figsize=(10, 8))
        top_n = 20
        feature_importance_df = pd.DataFrame({
            'feature': feature_cols_filtered,
            'importance': best_model.feature_importances_
        }).sort_values('importance', ascending=False).head(top_n)
        
        plt.barh(range(len(feature_importance_df)), feature_importance_df['importance'])
        plt.yticks(range(len(feature_importance_df)), feature_importance_df['feature'])
        plt.xlabel('Importance', fontsize=12)
        plt.title(f'Top {top_n} Feature Importances - {best_model_name}', 
                 fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('outputs/feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("   ✓ Saved: outputs/feature_importance.png")
    
    # Save model comparison
    comparison_df = pd.DataFrame({
        'Model': list(results.keys()),
        'Accuracy': [results[m]['accuracy'] for m in results.keys()],
        'AUC-ROC': [results[m]['auc_roc'] for m in results.keys()],
        'CV AUC Mean': [results[m]['cv_auc'] for m in results.keys()]
    }).sort_values('AUC-ROC', ascending=False)
    
    comparison_df.to_csv('outputs/model_comparison.csv', index=False)
    print("   ✓ Saved: outputs/model_comparison.csv")
    
    print("\n" + "=" * 60)
    print("MODEL TRAINING COMPLETE ")
    print("=" * 60)
    
    print(f"\nBest Model: {best_model_name}")
    print(f"  Accuracy: {results[best_model_name]['accuracy']:.3f}")
    print(f"  AUC-ROC:  {results[best_model_name]['auc_roc']:.3f}")
    print(f"  Features: {len(feature_cols_filtered)}")
    print(f"  Samples:  {len(X):,}")
    
    print("\nNext steps:")
    print("  python src/generate_shap.py")
    
    return best_model, X_test_scaled, y_test, scaler, feature_cols_filtered

if __name__ == "__main__":
    model, X_test, y_test, scaler, features = train_model()