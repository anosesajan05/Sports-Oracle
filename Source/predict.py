import pandas as pd
import numpy as np
import pickle
import os

def load_resources():
    model_path = 'best_model.pkl'
    stats_path = 'stats_bundle.pkl'
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    with open(stats_path, 'rb') as f:
        bundle = pickle.load(f)
        
    return model, bundle

def get_player_stats(player, surface, player_stats):
    if player not in player_stats:
        return {'win_rate': 0.5, 'surface_win_rate': 0.5, 'recent_form': 0.5}
    
    stats = player_stats[player]
    wr = stats['wins'] / stats['matches'] if stats['matches'] > 0 else 0.5
    
    s_stats = stats['surface_stats'].get(surface, {'wins': 0, 'matches': 0})
    swr = s_stats['wins'] / s_stats['matches'] if s_stats['matches'] > 0 else 0.5
    
    recent = stats['recent_results'][-10:]
    rf = sum(recent) / len(recent) if recent else 0.5
    
    return {'win_rate': wr, 'surface_win_rate': swr, 'recent_form': rf}

def get_h2h_stats(pa, pb, surface, h2h_stats):
    key = tuple(sorted([pa, pb]))
    if key not in h2h_stats:
        return {'wr': 0.5, 'swr': 0.5, 'recent': 0.5}
    
    h2h = h2h_stats[key]
    if h2h['matches'] == 0:
        return {'wr': 0.5, 'swr': 0.5, 'recent': 0.5}
    
    a_wr = h2h['a_wins'] / h2h['matches']
    s_data = h2h['surface'].get(surface, {'matches': 0, 'a_wins': 0})
    a_swr = s_data['a_wins'] / s_data['matches'] if s_data['matches'] > 0 else 0.5
    recent = h2h['recent'][-3:]
    a_recent = sum(recent) / len(recent) if recent else 0.5
    
    if pa == key[0]:
        return {'wr': a_wr, 'swr': a_swr, 'recent': a_recent}
    else:
        return {'wr': 1.0 - a_wr, 'swr': 1.0 - a_swr, 'recent': 1.0 - a_recent}

def predict_match():
    model, bundle = load_resources()
    player_stats = bundle['player_stats']
    h2h_stats = bundle['h2h_stats']
    feature_columns = bundle['columns']
    
    print("\n--- Tennis Oracle Prediction ---")
    p1_name = input("Player 1 Name: ").strip()
    p2_name = input("Player 2 Name: ").strip()
    p1_rank = float(input(f"{p1_name} Rank (current): ") or 500)
    p2_rank = float(input(f"{p2_name} Rank (current): ") or 500)
    p1_pts = float(input(f"{p1_name} Points (current): ") or 0)
    p2_pts = float(input(f"{p2_name} Points (current): ") or 0)
    
    surface = input("Surface (Hard/Clay/Grass): ").strip().capitalize()
    series = input("Series (e.g., Grand Slam, ATP250): ").strip()
    match_round = input("Round (e.g., 1st Round, The Final): ").strip()
    
    p1_odds = float(input(f"{p1_name} Odds: "))
    p2_odds = float(input(f"{p2_name} Odds: "))
    
    # Calculate Features
    p1_h = get_player_stats(p1_name, surface, player_stats)
    p2_h = get_player_stats(p2_name, surface, player_stats)
    h1 = get_h2h_stats(p1_name, p2_name, surface, h2h_stats)
    h2 = get_h2h_stats(p2_name, p1_name, surface, h2h_stats)
    
    p1_prob_raw = 1.0 / p1_odds
    p2_prob_raw = 1.0 / p2_odds
    prob_sum = p1_prob_raw + p2_prob_raw
    p1_mkt_prob = p1_prob_raw / prob_sum
    p2_mkt_prob = p2_prob_raw / prob_sum
    
    feature_dict = {
        'P1_Rank': p1_rank, 'P2_Rank': p2_rank,
        'P1_Pts': p1_pts, 'P2_Pts': p2_pts,
        'P1_WinRate': p1_h['win_rate'], 'P2_WinRate': p2_h['win_rate'],
        'P1_SurfaceWinRate': p1_h['surface_win_rate'], 'P2_SurfaceWinRate': p2_h['surface_win_rate'],
        'P1_RecentForm': p1_h['recent_form'], 'P2_RecentForm': p2_h['recent_form'],
        'P1_H2H_WinRate': h1['wr'], 'P2_H2H_WinRate': h2['wr'],
        'P1_H2H_SurfaceWinRate': h1['swr'], 'P2_H2H_SurfaceWinRate': h2['swr'],
        'P1_H2H_RecentWinRate': h1['recent'], 'P2_H2H_RecentWinRate': h2['recent'],
        'P1_ImpliedProb': p1_mkt_prob, 'P2_ImpliedProb': p2_mkt_prob,
        'P1_Odds': p1_odds, 'P2_Odds': p2_odds
    }
    
    # Handle Categorical
    for col in feature_columns:
        if col.startswith('Surface_') or col.startswith('Series_') or col.startswith('Round_'):
            feature_dict[col] = 0
            
    if f'Surface_{surface}' in feature_dict: feature_dict[f'Surface_{surface}'] = 1
    if f'Series_{series}' in feature_dict: feature_dict[f'Series_{series}'] = 1
    if f'Round_{match_round}' in feature_dict: feature_dict[f'Round_{match_round}'] = 1
    
    # Create DataFrame and ensure same column order
    input_df = pd.DataFrame([feature_dict])
    input_df = input_df[feature_columns]
    
    # Predict
    prob = model.predict_proba(input_df)[0][1]
    
    print("\n--- Result ---")
    print(f"Model Win Probability for {p1_name}: {prob*100:.2f}%")
    print(f"Model Win Probability for {p2_name}: {(1-prob)*100:.2f}%")
    print(f"Market Win Probability for {p1_name}: {p1_mkt_prob*100:.2f}%")
    
    edge = (prob - p1_mkt_prob) * 100
    print(f"Edge on {p1_name}: {edge:+.2f}%")
    
    if abs(edge) > 5:
        recommend = p1_name if edge > 0 else p2_name
        print(f"RECOMMENDATION: Value Bet on {recommend}")
    else:
        print("RECOMMENDATION: No significant value found.")

if __name__ == "__main__":
    try:
        predict_match()
    except Exception as e:
        print(f"Error: {e}")
