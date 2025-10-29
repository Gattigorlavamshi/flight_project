import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
import joblib
import os
from metrics import calc_classification_metrics

def load_and_preprocess_data(flight_path):
    """
    Load and preprocess BTS flight delay data
    """
    print(f"Loading data from {flight_path}...")
    print("This may take a moment for large files...")
    
   
    print("Checking available columns...")
    sample = pd.read_csv(flight_path, nrows=1)
    available_cols = sample.columns.tolist()
    
    
    usecols = ['Month', 'DayofMonth', 'DayOfWeek', 'Distance', 'Cancelled']
    
    
    if 'Operating_Airline' in available_cols:
        usecols.append('Operating_Airline')
    elif 'IATA_Code_Operating_Airline' in available_cols:
        usecols.append('IATA_Code_Operating_Airline')
    
   
    if 'Origin' in available_cols:
        usecols.append('Origin')
    if 'Dest' in available_cols:
        usecols.append('Dest')
    
    
    if 'CRSDepTime' in available_cols:
        usecols.append('CRSDepTime')
    
    
    if 'ArrDel15' in available_cols:
        usecols.append('ArrDel15')
    if 'ArrDelay' in available_cols:
        usecols.append('ArrDelay')
    
    print(f"Loading columns: {usecols}")
    df = pd.read_csv(flight_path, usecols=usecols, low_memory=False)
    
    print(f"✓ Loaded {len(df):,} records")
    
   
    if 'Cancelled' in df.columns:
        print(f"Removing cancelled flights...")
        df = df[df['Cancelled'] == 0].copy()
        print(f"✓ {len(df):,} records remaining after removing cancelled flights")
    
   
    if 'ArrDel15' in df.columns:
        print("Using ArrDel15 as target (1 = delayed >15 min)")
        df['is_delayed'] = df['ArrDel15'].fillna(0).astype(int)
    elif 'ArrDelay' in df.columns:
        print("Using ArrDelay as target (>15 min = delayed)")
        df['is_delayed'] = (df['ArrDelay'] > 15).fillna(0).astype(int)
    else:
        raise ValueError("No delay column found! Available columns: " + str(df.columns.tolist()))
    
    
    df = df.dropna(subset=['is_delayed'])
    
    # Extract hour from CRSDepTime if available
    if 'CRSDepTime' in df.columns:
        df['hour'] = (df['CRSDepTime'] // 100).fillna(0).astype(int)
        df['hour'] = df['hour'].clip(0, 23)
    else:
        df['hour'] = 12  # Default to noon if not available
    
    # Determine airline column name
    airline_col = None
    if 'Operating_Airline' in df.columns:
        airline_col = 'Operating_Airline'
    elif 'IATA_Code_Operating_Airline' in df.columns:
        airline_col = 'IATA_Code_Operating_Airline'
    
    # Build feature list dynamically
    feature_cols = []
    if airline_col:
        feature_cols.append(airline_col)
    if 'Origin' in df.columns:
        feature_cols.append('Origin')
    if 'Dest' in df.columns:
        feature_cols.append('Dest')
    
    # Add numeric features
    for col in ['Month', 'DayofMonth', 'DayOfWeek', 'hour', 'Distance']:
        if col in df.columns:
            feature_cols.append(col)
    
    print(f"\nFeatures selected: {feature_cols}")
    
    # Remove rows with missing values in features
    df = df.dropna(subset=feature_cols)
    
    print(f"✓ {len(df):,} records after cleaning")
    
    # Encode categorical variables
    categorical_cols = [col for col in feature_cols if df[col].dtype == 'object']
    label_encoders = {}
    
    if categorical_cols:
        print("\nEncoding categorical variables...")
        for col in categorical_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le
            print(f"  ✓ {col}: {len(le.classes_)} unique values")
    
    # Check class balance
    delayed_count = df['is_delayed'].sum()
    ontime_count = (df['is_delayed'] == 0).sum()
    delay_pct = (delayed_count / len(df)) * 100
    
    print(f"\n✓ Class Distribution:")
    print(f"  - Delayed (>15 min): {delayed_count:,} ({delay_pct:.1f}%)")
    print(f"  - On-time: {ontime_count:,} ({100-delay_pct:.1f}%)")
    
    # Sample data if too large (optional - remove if you want full dataset)
    if len(df) > 100000:
        print(f"\n⚠ Dataset is large ({len(df):,} rows). Sampling 100,000 records for faster training...")
        df = df.sample(n=100000, random_state=42)
        print(f"✓ Using {len(df):,} sampled records")
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Save encoders
    joblib.dump(label_encoders, 'models/label_encoders.pkl')
    print(f"\n✓ Saved label encoders")
    
    return df, feature_cols

def train_model(df, feature_cols):
    """
    Train Random Forest model for flight delay prediction
    """
    print("\n" + "="*60)
    print("TRAINING MODEL")
    print("="*60)
    
    X = df[feature_cols]
    y = df['is_delayed']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"✓ Training set: {len(X_train):,} samples")
    print(f"✓ Test set: {len(X_test):,} samples")
    
    # Train Random Forest
    print("\nTraining Random Forest model...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=100,
        min_samples_leaf=50,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    model.fit(X_train, y_train)
    print("✓ Model trained!")
    
    # Predictions
    print("\nEvaluating model...")
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    metrics = calc_classification_metrics(y_test, y_pred, y_pred_proba)
    
    print("\n" + "="*60)
    print("MODEL PERFORMANCE")
    print("="*60)
    print(f"Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1_score']:.4f}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"\nConfusion Matrix:")
    cm = metrics['confusion_matrix']
    print(f"  [[TN={cm[0][0]:,}, FP={cm[0][1]:,}]")
    print(f"   [FN={cm[1][0]:,}, TP={cm[1][1]:,}]]")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop Features by Importance:")
    for idx, row in feature_importance.iterrows():
        print(f"  {row['feature']:25s}: {row['importance']:.4f}")
    
    # Save everything
    joblib.dump(model, 'models/flight_delay_model.pkl')
    joblib.dump(feature_cols, 'models/feature_cols.pkl')
    joblib.dump(metrics, 'models/model_metrics.pkl')
    
    print("\n" + "="*60)
    print("✓ Model saved to 'models/flight_delay_model.pkl'")
    print("✓ Feature columns saved to 'models/feature_cols.pkl'")
    print("✓ Metrics saved to 'models/model_metrics.pkl'")
    print("="*60)
    print("\n🎉 SUCCESS! You can now run: python app.py")
    print("="*60)
    
    return model, metrics

if __name__ == "__main__":
    try:
        print("="*60)
        print("FLIGHT DELAY PREDICTION - MODEL TRAINING")
        print("="*60)
        
        # Load and preprocess data
        df, feature_cols = load_and_preprocess_data('flight_data.csv')
        
        # Train model
        model, metrics = train_model(df, feature_cols)
        
    except FileNotFoundError:
        print("\n❌ ERROR: flight_data.csv not found!")
        print("Please ensure the file exists in the current directory.\n")
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()