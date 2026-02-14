import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, confusion_matrix, brier_score_loss
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

def train_model(feature_file, model_output):
    df = pd.read_csv(feature_file)
    
    # Chronological split: Test on 2026 data
    df['Date'] = pd.to_datetime(df['Date'])
    train_df = df[df['Date'].dt.year < 2026]
    test_df = df[df['Date'].dt.year == 2026]
    
    # In a symmetric dataset, we have 2 rows per match.
    # For evaluation, we want to know if the model is consistent.
    print(f"Total rows: {len(df)}. Test rows: {len(test_df)}.")
    
    # Drop non-feature columns
    X_train = train_df.drop(columns=['Date', 'Target'])
    y_train = train_df['Target']
    X_test = test_df.drop(columns=['Date', 'Target'])
    y_test = test_df['Target']
    
    print(f"Training on {len(X_train)} matches, testing on {len(X_test)} matches.")
    
    # Train XGBoost
    model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # Evaluation
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    
    print(f"Accuracy: {acc:.4f}")
    print(f"ROC-AUC: {auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Match-level Accuracy (Symmetry Check)
    # Since rows are mirrored, they appear in pairs.
    # Row level accuracy is easy. Match level: does it pick the same winner?
    # We can group by Date and P1 features (or simply take every 2nd row)
    # But a more robust way is to just look at the average probe for (P1, P2) vs (P2, P1)
    
    # ROI and Market Comparison
    eval_df = test_df.copy()
    eval_df['Prob'] = y_proba
    eval_df['Prediction'] = y_pred
    
    # For ROI, we only bet ONCE per actual match to avoid double-counting.
    # We take rows where Target == 1 (Winner as P1) as the representative rows for betting.
    bet_df = eval_df[eval_df['Target'] == 1].copy()
    
    # Drop rows where odds are missing for financial evaluation
    initial_bet_len = len(bet_df)
    bet_df = bet_df.dropna(subset=['P1_Odds', 'P2_Odds'])
    if len(bet_df) < initial_bet_len:
        print(f"Dropped {initial_bet_len - len(bet_df)} match-pairs with missing odds from financial evaluation.")

    def calculate_roi(row):
        bet_amount = 10
        p1_odds = row['P1_Odds']
        p2_odds = row['P2_Odds']
        
        # In bet_df, P1 is always the winner (Target=1)
        # Prediction == 1 means we bet on P1 (Winner) -> Win
        # Prediction == 0 means we bet on P2 (Loser) -> Loss
        if row['Prediction'] == 1:
            return (p1_odds - 1) * bet_amount
        else:
            return -bet_amount

    bet_df['ROI'] = bet_df.apply(calculate_roi, axis=1)
    
    # Market Baseline (Bet on favorite)
    def favorite_roi(row):
        bet_amount = 10
        # Favorite has lower odds. In bet_df, P1 is always the winner.
        if row['P1_Odds'] <= row['P2_Odds']:
            return (row['P1_Odds'] - 1) * bet_amount # Bet on P1 (Winner)
        else:
            return -bet_amount # Bet on P2 (Loser)
            
    bet_df['Favorite_ROI'] = bet_df.apply(favorite_roi, axis=1)
    
    total_roi = bet_df['ROI'].sum()
    fav_roi = bet_df['Favorite_ROI'].sum()
    roi_pct = (total_roi / (len(bet_df) * 10)) * 100
    
    # Market Accuracy (on bet_df)
    market_pred = (bet_df['P1_Odds'] <= bet_df['P2_Odds']).astype(int)
    market_acc = accuracy_score(bet_df['Target'], market_pred)
    
    print(f"\n--- Financial & Market Evaluation ({len(bet_df)} matches) ---")
    print(f"Total Model Profit: {total_roi:.2f} units")
    print(f"Total Favorite Profit: {fav_roi:.2f} units")
    print(f"Model ROI: {roi_pct:.2f}%")
    print(f"Match-level Accuracy: {accuracy_score(bet_df['Target'], bet_df['Prediction']):.4f}")
    print(f"Market (Favorite) Accuracy: {market_acc:.4f}")
    
    # Log-loss comparison (Brier Score)
    model_brier = brier_score_loss(bet_df['Target'], bet_df['Prob'])
    market_p1_prob = (1.0 / bet_df['P1_Odds']) / (1.0/bet_df['P1_Odds'] + 1.0/bet_df['P2_Odds'])
    market_brier = brier_score_loss(bet_df['Target'], market_p1_prob)
    print(f"Model Brier Score: {model_brier:.4f}")
    print(f"Market Brier Score: {market_brier:.4f}")
    
    # Save model
    os.makedirs(os.path.dirname(model_output), exist_ok=True)
    with open(model_output, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to {model_output}")
    
    # Feature Importance
    plt.figure(figsize=(10, 8))
    feat_importances = pd.Series(model.feature_importances_, index=X_train.columns)
    feat_importances.nlargest(20).plot(kind='barh')
    plt.title("Top 20 Feature Importances")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('a:/Python projects/Tennis oracle/Data/Visualization/feature_importance.png')
    print("Feature importance plot saved to Data/Visualization/feature_importance.png")
    
    # Confusion Matrix
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.savefig('a:/Python projects/Tennis oracle/Data/Visualization/confusion_matrix.png')
    
    # Cumulative ROI Plot
    plt.figure(figsize=(10, 6))
    bet_df = bet_df.sort_values('Date')
    plt.plot(bet_df['Date'], bet_df['ROI'].cumsum(), label='Model ROI')
    plt.plot(bet_df['Date'], bet_df['Favorite_ROI'].cumsum(), label='Favorite ROI', alpha=0.7)
    plt.axhline(0, color='black', linestyle='--', alpha=0.3)
    plt.title('Cumulative ROI over Time (Symmetric Evaluation)')
    plt.xlabel('Date')
    plt.ylabel('Units')
    plt.legend()
    plt.savefig('a:/Python projects/Tennis oracle/Data/Visualization/cumulative_roi.png')
    print("ROI plot saved to Data/Visualization/cumulative_roi.png")

if __name__ == "__main__":
    FEATURE_FILE = 'a:/Python projects/Tennis oracle/Data/Training/features.csv'
    MODEL_OUTPUT = 'a:/Python projects/Tennis oracle/Source/best_model.pkl'
    train_model(FEATURE_FILE, MODEL_OUTPUT)
