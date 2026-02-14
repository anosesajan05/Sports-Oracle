import pandas as pd
import numpy as np
# import tqdm removed for simplicity
import os
import pickle

def engineer_features(input_file, output_file):
    df = pd.read_csv(input_file, parse_dates=['Date'])
    df = df.sort_values(['Date', 'Tournament'])
    
    # Define features to track
    player_stats = {} # {player_name: {'wins': 0, 'matches': 0, 'surface_stats': {}, 'recent_results': []}}
    h2h_stats = {} # {(player_a, player_b): {'matches': 0, 'a_wins': 0, 'surface': {}, 'recent': []}}
    
    features = []
    targets = []
    
    print("Calculating features...")
    count = 0
    for idx, row in df.iterrows():
        count += 1
        if count % 10000 == 0:
            print(f"Processed {count} rows...")
        winner = str(row['Winner'])
        loser = str(row['Loser'])
        surface = str(row['Surface'])
        
        # Odds
        w_odds = pd.to_numeric(row['AvgW'], errors='coerce')
        l_odds = pd.to_numeric(row['AvgL'], errors='coerce')

        def get_p_stats(player):
            if player not in player_stats:
                return {
                    'win_rate': 0.5,
                    'surface_win_rate': 0.5,
                    'recent_form': 0.5
                }
            stats = player_stats[player]
            wr = stats['wins'] / stats['matches'] if stats['matches'] > 0 else 0.5
            
            s_stats = stats['surface_stats'].get(surface, {'wins': 0, 'matches': 0})
            swr = s_stats['wins'] / s_stats['matches'] if s_stats['matches'] > 0 else 0.5
            
            recent = stats['recent_results'][-10:]
            rf = sum(recent) / len(recent) if recent else 0.5
            
            return {'win_rate': wr, 'surface_win_rate': swr, 'recent_form': rf}

        def get_h2h_stats(pa, pb):
            key = tuple(sorted([pa, pb]))
            if key not in h2h_stats:
                return {'wr': 0.5, 'swr': 0.5, 'recent': 0.5}
            
            h2h = h2h_stats[key]
            if h2h['matches'] == 0:
                return {'wr': 0.5, 'swr': 0.5, 'recent': 0.5}
            
            # Record is stored relative to key[0]
            a_wr = h2h['a_wins'] / h2h['matches']
            
            s_data = h2h['surface'].get(surface, {'matches': 0, 'a_wins': 0})
            a_swr = s_data['a_wins'] / s_data['matches'] if s_data['matches'] > 0 else 0.5
            
            recent = h2h['recent'][-3:]
            a_recent = sum(recent) / len(recent) if recent else 0.5
            
            if pa == key[0]:
                return {'wr': a_wr, 'swr': a_swr, 'recent': a_recent}
            else:
                return {'wr': 1.0 - a_wr, 'swr': 1.0 - a_swr, 'recent': 1.0 - a_recent}

        p1_hist = get_p_stats(winner)
        p2_hist = get_p_stats(loser)
        h2h_p1 = get_h2h_stats(winner, loser)
        h2h_p2 = get_h2h_stats(loser, winner)
        
        # Odds and Implied Probabilities
        p1_prob_raw = 1.0 / w_odds if w_odds > 0 else 0.5
        p2_prob_raw = 1.0 / l_odds if l_odds > 0 else 0.5
        prob_sum = p1_prob_raw + p2_prob_raw
        p1_prob = p1_prob_raw / prob_sum
        p2_prob = p2_prob_raw / prob_sum

        def create_feature_row(player1, player2, p1_h, p2_h, h1, h2, p1_o, p2_o, p1_p, p2_p, t):
            return {
                'Date': row['Date'],
                'P1_Rank': row['WRank'] if t == 1 else row['LRank'],
                'P2_Rank': row['LRank'] if t == 1 else row['WRank'],
                'P1_Pts': row['WPts'] if t == 1 else row['LPts'],
                'P2_Pts': row['LPts'] if t == 1 else row['WPts'],
                'P1_WinRate': p1_h['win_rate'],
                'P2_WinRate': p2_h['win_rate'],
                'P1_SurfaceWinRate': p1_h['surface_win_rate'],
                'P2_SurfaceWinRate': p2_h['surface_win_rate'],
                'P1_RecentForm': p1_h['recent_form'],
                'P2_RecentForm': p2_h['recent_form'],
                'P1_H2H_WinRate': h1['wr'],
                'P2_H2H_WinRate': h2['wr'],
                'P1_H2H_SurfaceWinRate': h1['swr'],
                'P2_H2H_SurfaceWinRate': h2['swr'],
                'P1_H2H_RecentWinRate': h1['recent'],
                'P2_H2H_RecentWinRate': h2['recent'],
                'P1_ImpliedProb': p1_p,
                'P2_ImpliedProb': p2_p,
                'P1_Odds': p1_o,
                'P2_Odds': p2_o,
                'Surface': surface,
                'Series': row['Series'],
                'Round': row['Round'],
                'Target': t
            }

        # Generate TWO rows per match for symmetry
        # Row 1: Winner as P1
        features.append(create_feature_row(winner, loser, p1_hist, p2_hist, h2h_p1, h2h_p2, w_odds, l_odds, p1_prob, p2_prob, 1))
        # Row 2: Loser as P1
        features.append(create_feature_row(loser, winner, p2_hist, p1_hist, h2h_p2, h2h_p1, l_odds, w_odds, p2_prob, p1_prob, 0))
        
        # Update stats AFTER calculating features for THIS match (Avoid leakage)
        def update_stats(w, l):
            # Update individual stats
            for p in [w, l]:
                if p not in player_stats:
                    player_stats[p] = {'wins': 0, 'matches': 0, 'surface_stats': {}, 'recent_results': []}
            
            ps_w, ps_l = player_stats[w], player_stats[l]
            ps_w['matches'] += 1
            ps_w['wins'] += 1
            ps_l['matches'] += 1
            
            for p, won in [(w, True), (l, False)]:
                ps = player_stats[p]
                if surface not in ps['surface_stats']:
                    ps['surface_stats'][surface] = {'wins': 0, 'matches': 0}
                ps['surface_stats'][surface]['matches'] += 1
                if won: ps['surface_stats'][surface]['wins'] += 1
                ps['recent_results'].append(1 if won else 0)

            # Update H2H stats
            key = tuple(sorted([w, l]))
            if key not in h2h_stats:
                h2h_stats[key] = {'matches': 0, 'a_wins': 0, 'surface': {}, 'recent': []}
            
            h2h = h2h_stats[key]
            h2h['matches'] += 1
            
            if surface not in h2h['surface']:
                h2h['surface'][surface] = {'matches': 0, 'a_wins': 0}
            h2h['surface'][surface]['matches'] += 1
            
            if w == key[0]:
                h2h['a_wins'] += 1
                h2h['surface'][surface]['a_wins'] += 1
                h2h['recent'].append(1)
            else:
                h2h['recent'].append(0)

        update_stats(winner, loser)

    feature_df = pd.DataFrame(features)
    
    # Handle categorical variables
    feature_df = pd.get_dummies(feature_df, columns=['Surface', 'Series', 'Round'])
    
    # Fill missing values
    feature_df['P1_Rank'] = pd.to_numeric(feature_df['P1_Rank'], errors='coerce').fillna(500)
    feature_df['P2_Rank'] = pd.to_numeric(feature_df['P2_Rank'], errors='coerce').fillna(500)
    feature_df['P1_Pts'] = pd.to_numeric(feature_df['P1_Pts'], errors='coerce').fillna(0)
    feature_df['P2_Pts'] = pd.to_numeric(feature_df['P2_Pts'], errors='coerce').fillna(0)
    feature_df['P2_Odds'] = pd.to_numeric(feature_df['P2_Odds'], errors='coerce')

    feature_df.to_csv(output_file, index=False)
    print(f"Saved {len(feature_df)} symmetric features to {output_file}")
    
    # Save stats and column schema for prediction script
    stats_bundle = {
        'player_stats': player_stats,
        'h2h_stats': h2h_stats,
        'columns': feature_df.columns.drop(['Date', 'Target']).tolist()
    }
    with open('Source/stats_bundle.pkl', 'wb') as f:
        pickle.dump(stats_bundle, f)
    print("Saved stats_bundle.pkl to Source/")

if __name__ == "__main__":
    INPUT_FILE = 'a:/Python projects/Tennis oracle/Data/processed/consolidated_data.csv'
    OUTPUT_FILE = 'a:/Python projects/Tennis oracle/Data/Training/features.csv'
    engineer_features(INPUT_FILE, OUTPUT_FILE)
