import math
import os
import pandas as pd
from flask import Flask, render_template, jsonify, request

from config import (
    IPL_FILE, FOOTBALL_FILE, NBA_FILE,
    IPL_TEAMS, IPL_VENUES, IPL_HOME_VENUES,
    FOOTBALL_TEAMS, NBA_TEAMS
)
from models import models_db, init_all_models

app = Flask(__name__)

# Initialize datasets and models
init_all_models()


# ==========================================
# FLASK HTTP ROUTING & ENDPOINTS
# ==========================================

@app.route('/')
def home():
    """Renders the landing page."""
    return render_template('index.html')


@app.route('/predict')
def predict_page():
    """Renders the prediction dashboard page."""
    # Pre-select sport from query parameter if provided, default to ipl
    selected_sport = request.args.get('sport', 'ipl')
    if selected_sport not in ['ipl', 'football', 'nba']:
        selected_sport = 'ipl'
        
    return render_template(
        'predict.html',
        selected_sport=selected_sport,
        ipl_teams=sorted(IPL_TEAMS),
        venues=sorted(IPL_VENUES),
        football_teams=sorted(FOOTBALL_TEAMS),
        nba_teams=sorted(NBA_TEAMS)
    )


@app.route('/about')
def about():
    """Renders the about page."""
    return render_template(
        'about.html',
        ipl_metrics=models_db.get('ipl', {}),
        football_metrics=models_db.get('football', {}),
        nba_metrics=models_db.get('nba', {})
    )


# ==========================================
# VALIDATION & INFERENCE HELPERS
# ==========================================

def _parse_bounded_number(raw, default, cast, min_val, max_val, field_name):
    """Parse a numeric request field, rejecting booleans, non-finite values, and out-of-range inputs."""
    if raw is None or raw == '':
        return default
    if isinstance(raw, bool):
        raise ValueError(f"Invalid {field_name}: must be a number")
    try:
        value = cast(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid {field_name}: must be a number") from exc
    if not math.isfinite(float(value)):
        raise ValueError(f"Invalid {field_name}: must be finite")
    if value < min_val or value > max_val:
        raise ValueError(f"Invalid {field_name}: must be between {min_val} and {max_val}")
    return value


def _positive_class_prob(clf, input_df):
    """Return predicted probability for class 1 using clf.classes_ ordering."""
    classes = list(clf.classes_)
    probs = clf.predict_proba(input_df)[0]
    if 1 in classes:
        return float(probs[classes.index(1)])
    return 0.0


# ==========================================
# API ENDPOINTS FOR DYNAMIC INTERACTION
# ==========================================

@app.route('/api/team_stats')
def api_team_stats():
    """Returns historical averages for dynamic stats preloading on the frontend."""
    sport = request.args.get('sport')
    t1 = request.args.get('team1')
    t2 = request.args.get('team2')
    
    if not sport or not t1 or not t2:
        return jsonify({'error': 'Missing parameters'}), 400
        
    try:
        if sport == 'football':
            if t1 not in FOOTBALL_TEAMS or t2 not in FOOTBALL_TEAMS:
                return jsonify({'error': 'Invalid football team'}), 400
            df = pd.read_csv(FOOTBALL_FILE)
            
            # Find stats for home team overall
            t1_home = df[df['home_team'] == t1]
            
            # Calculate average home team statistics
            avg_pos = int(t1_home['possession'].mean()) if len(t1_home) > 0 else 50
            avg_shots = round(t1_home['shots_on_target'].mean(), 1) if len(t1_home) > 0 else 5.0
            
            # Default fallback if NaN
            if pd.isna(avg_pos): avg_pos = 50
            if pd.isna(avg_shots): avg_shots = 5.0
            
            return jsonify({
                'possession': avg_pos,
                'shots_on_target': avg_shots
            })
            
        elif sport == 'nba':
            if t1 not in NBA_TEAMS or t2 not in NBA_TEAMS:
                return jsonify({'error': 'Invalid NBA team'}), 400
            df = pd.read_csv(NBA_FILE)
            
            # Filter matches for the home team
            t1_home = df[df['home_team'] == t1]
            
            # Average rebounds, assists, shooting percentage for home team
            avg_reb = int(t1_home['rebounds'].mean()) if len(t1_home) > 0 else 44
            avg_ast = int(t1_home['assists'].mean()) if len(t1_home) > 0 else 24
            avg_pct = round(t1_home['shooting_percentage'].mean(), 1) if len(t1_home) > 0 else 46.0
            
            if pd.isna(avg_reb): avg_reb = 44
            if pd.isna(avg_ast): avg_ast = 24
            if pd.isna(avg_pct): avg_pct = 46.0
            
            return jsonify({
                'rebounds': avg_reb,
                'assists': avg_ast,
                'shooting_percentage': avg_pct
            })
            
        elif sport == 'ipl':
            if t1 not in IPL_TEAMS or t2 not in IPL_TEAMS:
                return jsonify({'error': 'Invalid IPL team'}), 400
            # For IPL, let's suggest venue based on Team 1's home ground
            suggested_venue = IPL_HOME_VENUES.get(t1, IPL_VENUES[0])
            return jsonify({
                'suggested_venue': suggested_venue
            })
            
        return jsonify({'error': 'Invalid sport'}), 400
        
    except Exception:
        app.logger.exception('Failed to load team stats')
        return jsonify({'error': 'Failed to load team statistics'}), 500


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """Performs ML inference and returns prediction result card data."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or 'sport' not in data:
        return jsonify({'error': 'Invalid input data'}), 400
        
    sport = data['sport']
    
    try:
        # Load datasets to fetch recent history
        if sport == 'ipl':
            t1 = data.get('team1')
            t2 = data.get('team2')
            toss_winner = data.get('toss_winner')
            toss_decision = data.get('toss_decision', 'field')
            venue = data.get('venue')
            
            if not t1 or not t2 or t1 not in IPL_TEAMS or t2 not in IPL_TEAMS:
                return jsonify({'error': 'Invalid IPL team selection'}), 400
            if t1 == t2:
                return jsonify({'error': 'Teams must be different'}), 400
            if toss_winner not in (t1, t2):
                return jsonify({'error': 'Toss winner must be one of the selected teams'}), 400
            if toss_decision not in ('bat', 'field'):
                return jsonify({'error': 'Invalid toss decision'}), 400
            if not venue or venue not in IPL_VENUES:
                return jsonify({'error': 'Invalid venue selection'}), 400
                
            # Run inference
            clf = models_db['ipl']['classifier']
            reg = models_db['ipl']['regressor']
            
            input_df = pd.DataFrame([{
                'team1': t1,
                'team2': t2,
                'toss_winner': toss_winner,
                'toss_decision': toss_decision,
                'venue': venue
            }])
            
            # Predict win probability (for Team 1)
            prob_team1 = _positive_class_prob(clf, input_df)
            prob_team2 = 1.0 - prob_team1
            
            if prob_team1 >= prob_team2:
                pred_winner = t1
                win_prob = round(prob_team1 * 100, 1)
            else:
                pred_winner = t2
                win_prob = round(prob_team2 * 100, 1)
                
            # Predict scores
            # Input for regressor is team1, team2, venue
            reg_input = pd.DataFrame([{
                'team1': t1,
                'team2': t2,
                'venue': venue
            }])
            scores = reg.predict(reg_input)[0]
            pred_t1_runs = int(round(scores[0]))
            pred_t2_runs = int(round(scores[1]))
            
            # Load recent history
            df_hist = pd.read_csv(IPL_FILE)
            history = df_hist[
                ((df_hist['team1'] == t1) & (df_hist['team2'] == t2)) |
                ((df_hist['team1'] == t2) & (df_hist['team2'] == t1))
            ].head(5).to_dict(orient='records')
            
            return jsonify({
                'success': True,
                'predicted_winner': pred_winner,
                'win_probability': win_prob,
                'team1': t1,
                'team2': t2,
                'expected_score': f"{t1}: {pred_t1_runs} runs, {t2}: {pred_t2_runs} runs",
                'expected_details': {
                    'team1_val': pred_t1_runs,
                    'team2_val': pred_t2_runs,
                    'label': 'Expected Runs'
                },
                'model_accuracy': models_db['ipl']['accuracy'],
                'model_name': 'Random Forest Classifier & Regressor',
                'history': history
            })
            
        elif sport == 'football':
            ht = data.get('home_team')
            at = data.get('away_team')
            if not ht or not at or ht not in FOOTBALL_TEAMS or at not in FOOTBALL_TEAMS:
                return jsonify({'error': 'Invalid football team selection'}), 400
            if ht == at:
                return jsonify({'error': 'Teams must be different'}), 400
            possession = _parse_bounded_number(data.get('possession'), 50, int, 0, 100, 'possession')
            shots = _parse_bounded_number(data.get('shots_on_target'), 5, int, 0, 50, 'shots_on_target')
                
            clf = models_db['football']['classifier']
            reg = models_db['football']['regressor']
            
            input_df = pd.DataFrame([{
                'home_team': ht,
                'away_team': at,
                'possession': possession,
                'shots_on_target': shots
            }])
            
            # Predict probabilities for Home, Away, Draw
            # Classes are: ['Away', 'Draw', 'Home'] or similar. Let's inspect clf.classes_
            classes = list(clf.classes_)
            prob_arr = clf.predict_proba(input_df)[0]
            probs = dict(zip(classes, prob_arr))
            
            # Predict expected winner based on highest probability
            pred_winner_val = clf.predict(input_df)[0]
            if pred_winner_val == 'Home':
                pred_winner = ht
                win_prob = round(probs['Home'] * 100, 1)
            elif pred_winner_val == 'Away':
                pred_winner = at
                win_prob = round(probs['Away'] * 100, 1)
            else:
                pred_winner = "Draw"
                win_prob = round(probs['Draw'] * 100, 1)
                
            # Predict score
            goals = reg.predict(input_df)[0]
            pred_ht_goals = max(0, int(round(goals[0])))
            pred_at_goals = max(0, int(round(goals[1])))
            
            # Load recent history
            df_hist = pd.read_csv(FOOTBALL_FILE)
            history = df_hist[
                ((df_hist['home_team'] == ht) & (df_hist['away_team'] == at)) |
                ((df_hist['home_team'] == at) & (df_hist['away_team'] == ht))
            ].head(5).to_dict(orient='records')
            
            # Format history to make it look clean
            formatted_history = []
            for h in history:
                formatted_history.append({
                    'team1': h['home_team'],
                    'team2': h['away_team'],
                    'winner': h['home_team'] if h['winner'] == 'Home' else (h['away_team'] if h['winner'] == 'Away' else 'Draw'),
                    'score': f"{h['home_goals']} - {h['away_goals']}"
                })
                
            return jsonify({
                'success': True,
                'predicted_winner': pred_winner,
                'win_probability': win_prob,
                'team1': ht,
                'team2': at,
                'expected_score': f"{ht} {pred_ht_goals} - {pred_at_goals} {at}",
                'expected_details': {
                    'team1_val': pred_ht_goals,
                    'team2_val': pred_at_goals,
                    'label': 'Expected Goals'
                },
                'model_accuracy': models_db['football']['accuracy'],
                'model_name': 'Random Forest Classifier & Regressor',
                'history': formatted_history
            })
            
        elif sport == 'nba':
            ht = data.get('home_team')
            at = data.get('away_team')
            if not ht or not at or ht not in NBA_TEAMS or at not in NBA_TEAMS:
                return jsonify({'error': 'Invalid NBA team selection'}), 400
            if ht == at:
                return jsonify({'error': 'Teams must be different'}), 400
            rebounds = _parse_bounded_number(data.get('rebounds'), 44, int, 0, 100, 'rebounds')
            assists = _parse_bounded_number(data.get('assists'), 25, int, 0, 100, 'assists')
            shooting_percentage = _parse_bounded_number(
                data.get('shooting_percentage'), 46.0, float, 0.0, 100.0, 'shooting_percentage'
            )
                
            clf = models_db['nba']['classifier']
            reg = models_db['nba']['regressor']
            
            input_df = pd.DataFrame([{
                'home_team': ht,
                'away_team': at,
                'rebounds': rebounds,
                'assists': assists,
                'shooting_percentage': shooting_percentage
            }])
            
            # Predict win probability (for Home team)
            prob_home = _positive_class_prob(clf, input_df)
            prob_away = 1.0 - prob_home
            
            if prob_home >= prob_away:
                pred_winner = ht
                win_prob = round(prob_home * 100, 1)
            else:
                pred_winner = at
                win_prob = round(prob_away * 100, 1)
                
            # Predict score
            scores = reg.predict(input_df)[0]
            pred_ht_score = int(round(scores[0]))
            pred_at_score = int(round(scores[1]))
            
            # Load recent history
            df_hist = pd.read_csv(NBA_FILE)
            history = df_hist[
                ((df_hist['home_team'] == ht) & (df_hist['away_team'] == at)) |
                ((df_hist['home_team'] == at) & (df_hist['away_team'] == ht))
            ].head(5).to_dict(orient='records')
            
            # Format history
            formatted_history = []
            for h in history:
                formatted_history.append({
                    'team1': h['home_team'],
                    'team2': h['away_team'],
                    'winner': h['home_team'] if h['winner'] == 'Home' else h['away_team'],
                    'score': f"{h['home_score']} - {h['away_score']}"
                })
                
            return jsonify({
                'success': True,
                'predicted_winner': pred_winner,
                'win_probability': win_prob,
                'team1': ht,
                'team2': at,
                'expected_score': f"{ht} {pred_ht_score} - {pred_at_score} {at}",
                'expected_details': {
                    'team1_val': pred_ht_score,
                    'team2_val': pred_at_score,
                    'label': 'Expected Points'
                },
                'model_accuracy': models_db['nba']['accuracy'],
                'model_name': 'Random Forest Classifier & Regressor',
                'history': formatted_history
            })
            
        return jsonify({'error': 'Invalid sport'}), 400
        
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception:
        app.logger.exception('Prediction failed')
        return jsonify({'error': 'Prediction failed due to an internal error'}), 500


if __name__ == '__main__':
    # Running Flask app on local dev server; debug must be explicitly enabled.
    debug_mode = os.environ.get('FLASK_DEBUG', '').lower() in ('1', 'true', 'yes')
    host = os.environ.get('FLASK_HOST', '127.0.0.1')
    app.run(debug=debug_mode, host=host, port=5080)
