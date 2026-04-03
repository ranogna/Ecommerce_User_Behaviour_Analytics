from flask import Flask, jsonify, request, render_template
import joblib, json, os, numpy as np

from ml_pipeline import session_payload_for_api, sample_user_sessions

app = Flask(__name__)
BASE = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE, 'models')

DEFAULT_FEATURE_ORDER = [
    'total_events', 'view_count', 'cart_count', 'unique_products',
    'total_spent', 'avg_price', 'max_price',
    'session_hour', 'is_weekend',
    'session_duration', 'avg_time_between_events', 'max_time_gap',
    'cart_to_view_ratio', 'intent_score',
    'brand_enc', 'cat_enc',
]


def load_json(name):
    with open(os.path.join(MODEL_DIR, name)) as f:
        return json.load(f)


def load_feature_order():
    path = os.path.join(MODEL_DIR, 'features.json')
    if os.path.isfile(path):
        with open(path) as f:
            order = json.load(f)
            if isinstance(order, list) and order:
                return order
    return DEFAULT_FEATURE_ORDER


def build_feature_row(body):
    """Match ml_pipeline training: log1p on spends/duration; ratio & intent from session or derived."""
    view = float(body.get('view_count', 0))
    cart = float(body.get('cart_count', 0))
    avg_time = float(body.get('avg_time_between_events', 0))

    ratio = body.get('cart_to_view_ratio')
    if ratio is None:
        ratio = cart / (view + 1)
    intent = body.get('intent_score')
    if intent is None:
        intent = 0.6 * cart + 0.3 * view - 0.0005 * avg_time

    raw_ts = float(body.get('total_spent', 0))
    raw_ap = float(body.get('avg_price', 0))
    raw_mp = float(body.get('max_price', 0))
    raw_sd = float(body.get('session_duration', 0))

    vals = {
        'total_events': float(body.get('total_events', 0)),
        'view_count': view,
        'cart_count': cart,
        'unique_products': float(body.get('unique_products', 0)),
        'total_spent': np.log1p(max(raw_ts, 0)),
        'avg_price': np.log1p(max(raw_ap, 0)),
        'max_price': np.log1p(max(raw_mp, 0)),
        'session_hour': float(body.get('session_hour', 0)),
        'is_weekend': float(body.get('is_weekend', 0)),
        'session_duration': np.log1p(max(raw_sd, 0)),
        'avg_time_between_events': avg_time,
        'max_time_gap': float(body.get('max_time_gap', 0)),
        'cart_to_view_ratio': float(ratio),
        'intent_score': float(intent),
        'brand_enc': float(body.get('brand_enc', 0)),
        'cat_enc': float(body.get('cat_enc', 0)),
    }
    order = load_feature_order()
    return np.array([[vals[k] for k in order]])


def recommend_action(prob):
    if prob > 0.7:
        return "Show premium recommendations"
    if prob > 0.4:
        return "Offer discount"
    return "Retarget user"


def risk_level(prob):
    if prob > 0.75:
        return "High Value"
    if prob > 0.4:
        return "Potential"
    return "At Risk"


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/eda')
def api_eda():
    try:
        return jsonify(load_json('eda.json'))
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/results')
def api_results():
    try:
        return jsonify(load_json('results.json'))
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/roc/<path:slug>')
def api_roc(slug):
    try:
        model_name = slug.replace('_', ' ')
        data = load_json('results.json')
        if model_name not in data or 'roc' not in data[model_name]:
            return jsonify({'error': 'ROC data not available for this model'}), 404
        return jsonify(data[model_name]['roc'])
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/session/<path:session_id>')
def api_session(session_id):
    payload, err = session_payload_for_api(session_id)
    if err:
        return jsonify(err), 404
    return jsonify(payload)


@app.route('/api/sample_sessions')
def api_sample_sessions():
    try:
        n = int(request.args.get('limit', 12))
    except ValueError:
        n = 12
    n = min(max(n, 1), 50)
    try:
        return jsonify({'sessions': sample_user_sessions(limit=n)})
    except Exception as e:
        return jsonify({'error': str(e), 'sessions': []}), 500


@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        body = request.json

        results = load_json('results.json')
        best = results['best_model']
        fi = results['feature_importance']

        le_brand = joblib.load(os.path.join(MODEL_DIR, 'le_brand.pkl'))
        le_cat = joblib.load(os.path.join(MODEL_DIR, 'le_cat.pkl'))
        scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
        model = joblib.load(os.path.join(MODEL_DIR, f"{best.replace(' ', '_')}.pkl"))

        try:
            brand_enc = le_brand.transform([body.get('brand', 'unknown')])[0]
        except Exception:
            brand_enc = 0
        try:
            cat_enc = le_cat.transform([body.get('category', 'unknown')])[0]
        except Exception:
            cat_enc = 0

        body = {**body, 'brand_enc': brand_enc, 'cat_enc': cat_enc}
        row = build_feature_row(body)

        use_scaled = best in ['Logistic Regression', 'Neural Network']
        X_input = scaler.transform(row) if use_scaled else row

        proba = model.predict_proba(X_input)[0][1]
        pred = int(proba >= 0.5)

        confidence = abs(proba - 0.5) * 2
        action = recommend_action(proba)
        risk = risk_level(proba)

        top_features = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:3]

        return jsonify({
            'purchase_probability': round(proba * 100, 2),
            'confidence': round(confidence * 100, 2),
            'prediction': 'Will Purchase' if pred else 'Will NOT Purchase',
            'recommended_action': action,
            'risk_segment': risk,
            'top_factors': top_features,
            'model_used': best,
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True)
