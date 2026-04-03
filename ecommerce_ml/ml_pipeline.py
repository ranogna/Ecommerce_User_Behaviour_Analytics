import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix, roc_curve
from sklearn.utils import resample
import joblib, json, os, warnings
warnings.filterwarnings('ignore')

DATA_PATH = os.path.join(os.path.dirname(__file__), 'data', 'event.xlsx')
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')


def sample_user_sessions(limit=12):
    """Distinct user_session values from event.xlsx; random subset if there are more than limit."""
    if not os.path.isfile(DATA_PATH):
        return []
    import random

    try:
        df = pd.read_excel(DATA_PATH, usecols=['user_session'])
    except Exception:
        df = pd.read_excel(DATA_PATH)
        if 'user_session' not in df.columns:
            return []
        df = df[['user_session']]

    col = df['user_session'].astype(str).str.strip()
    ids = col[(col != '') & (col.str.lower() != 'nan')].unique().tolist()
    if len(ids) <= limit:
        return ids
    return random.sample(ids, limit)


def load_and_preprocess():
    df = pd.read_excel(DATA_PATH)

    df['event_time'] = pd.to_datetime(df['event_time'], utc=True, errors='coerce')
    df['hour'] = df['event_time'].dt.hour
    df['day_of_week'] = df['event_time'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

    df['category_code'] = df['category_code'].fillna('unknown')
    df['brand'] = df['brand'].fillna('unknown')

    df['category_main'] = df['category_code'].apply(
        lambda x: x.split('.')[0] if '.' in str(x) else x
    )

    df = df.sort_values(['user_id', 'user_session', 'event_time'])

    df['time_diff'] = df.groupby(['user_id', 'user_session'])['event_time'] \
        .diff().dt.total_seconds().fillna(0)

    session_features = df.groupby(['user_id', 'user_session']).agg(
        total_events=('event_type', 'count'),
        view_count=('event_type', lambda x: (x == 'view').sum()),
        cart_count=('event_type', lambda x: (x == 'cart').sum()),
        unique_products=('product_id', 'nunique'),
        total_spent=('price', 'sum'),
        avg_price=('price', 'mean'),
        max_price=('price', 'max'),
        session_hour=('hour', 'first'),
        is_weekend=('is_weekend', 'first'),

        session_duration=('event_time', lambda x: (
            (x.max() - x.min()).total_seconds() if len(x) > 1 else 0
        )),
        avg_time_between_events=('time_diff', 'mean'),
        max_time_gap=('time_diff', 'max'),

        purchased=('event_type', lambda x: int((x == 'purchase').any()))
    ).reset_index()

    session_features['cart_to_view_ratio'] = session_features['cart_count'] / (session_features['view_count'] + 1)

    session_features['intent_score'] = (
        0.6 * session_features['cart_count'] +
        0.3 * session_features['view_count'] -
        0.0005 * session_features['avg_time_between_events']
    )

    # Log transform
    session_features['total_spent'] = np.log1p(session_features['total_spent'])
    session_features['avg_price'] = np.log1p(session_features['avg_price'])
    session_features['max_price'] = np.log1p(session_features['max_price'])
    session_features['session_duration'] = np.log1p(session_features['session_duration'])

    brand_map = df.groupby(['user_id', 'user_session'])['brand'].agg(lambda x: x.mode()[0]).reset_index()
    cat_map = df.groupby(['user_id', 'user_session'])['category_main'].agg(lambda x: x.mode()[0]).reset_index()

    session_features = session_features.merge(brand_map, on=['user_id', 'user_session'])
    session_features = session_features.merge(cat_map, on=['user_id', 'user_session'])

    le_brand = LabelEncoder()
    le_cat = LabelEncoder()

    session_features['brand_enc'] = le_brand.fit_transform(session_features['brand'].astype(str))
    session_features['cat_enc'] = le_cat.fit_transform(session_features['category_main'].astype(str))

    joblib.dump(le_brand, os.path.join(MODEL_DIR, 'le_brand.pkl'))
    joblib.dump(le_cat, os.path.join(MODEL_DIR, 'le_cat.pkl'))

    FEATURES = [
        'total_events','view_count','cart_count','unique_products',
        'total_spent','avg_price','max_price',
        'session_hour','is_weekend',
        'session_duration','avg_time_between_events','max_time_gap',
        'cart_to_view_ratio','intent_score',
        'brand_enc','cat_enc'
    ]

    X = session_features[FEATURES]
    y = session_features['purchased']

    with open(os.path.join(MODEL_DIR, 'features.json'), 'w') as f:
        json.dump(FEATURES, f)

    return X, y


def _resolve_user_session(df, raw_id, min_prefix_len=6):
    """Exact match first, then case-insensitive exact, then unique prefix (shortened ID)."""
    sid = str(raw_id).strip()
    if not sid:
        return None, {'error': 'Session not found'}

    col = df['user_session'].astype(str)

    if col.eq(sid).any():
        return col[col.eq(sid)].iloc[0], None

    mask_ci = col.str.lower().eq(sid.lower())
    if mask_ci.any():
        return col[mask_ci].iloc[0], None

    if len(sid) < min_prefix_len:
        return None, {
            'error': f'Prefix must be at least {min_prefix_len} characters, or paste the full session ID.',
        }

    pref = sid.lower()
    mask = col.str.lower().str.startswith(pref, na=False)
    candidates = df.loc[mask, 'user_session'].astype(str).unique()
    if len(candidates) == 0:
        return None, {'error': 'Session not found'}
    if len(candidates) > 1:
        return None, {
            'error': f'Ambiguous prefix ({len(candidates)} sessions match). Enter more characters.',
        }
    return str(candidates[0]), None


def session_payload_for_api(session_id):
    """Build session JSON for /api/session/<id> (display + model input). Requires data/event.xlsx."""
    if not os.path.isfile(DATA_PATH):
        return None, {'error': 'Dataset not found. Add data/event.xlsx and restart the server.'}

    df = pd.read_excel(DATA_PATH)

    df['event_time'] = pd.to_datetime(df['event_time'], utc=True, errors='coerce')
    df['hour'] = df['event_time'].dt.hour
    df['day_of_week'] = df['event_time'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

    df['category_code'] = df['category_code'].fillna('unknown')
    df['brand'] = df['brand'].fillna('unknown')
    df['category_main'] = df['category_code'].apply(
        lambda x: x.split('.')[0] if '.' in str(x) else x
    )

    resolved, err = _resolve_user_session(df, session_id)
    if err:
        return None, err

    sub = df[df['user_session'].astype(str) == resolved].sort_values('event_time')

    sub = sub.copy()
    sub['time_diff'] = sub['event_time'].diff().dt.total_seconds().fillna(0)

    view_count = int((sub['event_type'] == 'view').sum())
    cart_count = int((sub['event_type'] == 'cart').sum())
    purchase_count = int((sub['event_type'] == 'purchase').sum())
    total_events = int(len(sub))
    unique_products = int(sub['product_id'].nunique())
    raw_total_spent = float(sub['price'].sum())
    raw_avg_price = float(sub['price'].mean())
    raw_max_price = float(sub['price'].max())

    if len(sub) > 1:
        session_duration_sec = float((sub['event_time'].max() - sub['event_time'].min()).total_seconds())
    else:
        session_duration_sec = 0.0
    avg_time_between_events = float(sub['time_diff'].mean())
    max_time_gap = float(sub['time_diff'].max())

    brand = str(sub['brand'].mode().iloc[0]) if len(sub['brand'].mode()) else 'unknown'
    category = str(sub['category_main'].mode().iloc[0]) if len(sub['category_main'].mode()) else 'unknown'

    cart_to_view_ratio = cart_count / (view_count + 1)
    intent_score = 0.6 * cart_count + 0.3 * view_count - 0.0005 * avg_time_between_events

    le_brand_path = os.path.join(MODEL_DIR, 'le_brand.pkl')
    le_cat_path = os.path.join(MODEL_DIR, 'le_cat.pkl')
    if os.path.isfile(le_brand_path) and os.path.isfile(le_cat_path):
        le_brand = joblib.load(le_brand_path)
        le_cat = joblib.load(le_cat_path)
        try:
            brand_enc = int(le_brand.transform([brand])[0])
        except Exception:
            brand_enc = 0
        try:
            cat_enc = int(le_cat.transform([category])[0])
        except Exception:
            cat_enc = 0
    else:
        brand_enc, cat_enc = 0, 0

    event_timeline = sub.sort_values('event_time')['event_type'].tolist()
    products = []
    for _, r in sub.drop_duplicates(subset=['product_id'], keep='first').iterrows():
        products.append({
            'product_id': r['product_id'],
            'category_code': r['category_code'] if pd.notna(r.get('category_code')) else '',
            'brand': r['brand'] if pd.notna(r.get('brand')) else '',
            'price': float(r['price']) if pd.notna(r.get('price')) else None,
        })

    payload = {
        'session_id': resolved,
        'user_id': str(sub['user_id'].iloc[0]),
        'total_events': total_events,
        'view_count': view_count,
        'cart_count': cart_count,
        'purchase_count': purchase_count,
        'unique_products': unique_products,
        'total_spent': raw_total_spent,
        'avg_price': raw_avg_price,
        'max_price': raw_max_price,
        'brand': brand,
        'category': category,
        'session_hour': int(sub['hour'].iloc[0]),
        'is_weekend': int(sub['is_weekend'].iloc[0]),
        'session_duration': session_duration_sec,
        'avg_time_between_events': avg_time_between_events,
        'max_time_gap': max_time_gap,
        'cart_to_view_ratio': cart_to_view_ratio,
        'intent_score': intent_score,
        'brand_enc': brand_enc,
        'cat_enc': cat_enc,
        'event_timeline': event_timeline,
        'products': products,
    }
    return payload, None


def train_models(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    # Balance data
    train_df = X_train.copy()
    train_df['target'] = y_train.values

    majority = train_df[train_df.target == 0]
    minority = train_df[train_df.target == 1]

    minority_upsampled = resample(minority, replace=True,
                                 n_samples=len(majority), random_state=42)

    train_balanced = pd.concat([majority, minority_upsampled])

    y_train = train_balanced['target']
    X_train = train_balanced.drop(columns=['target'])

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.pkl'))

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced'),
        'Decision Tree': DecisionTreeClassifier(max_depth=8),
        'Random Forest': RandomForestClassifier(n_estimators=100, n_jobs=-1),
        'Neural Network': MLPClassifier(hidden_layer_sizes=(64,32), max_iter=300)
    }

    results = {}
    trained_models = {}

    best_f1 = -1
    best_model_name = None

    for name, model in models.items():
        use_scaled = name in ['Logistic Regression','Neural Network']
        Xtr = X_train_sc if use_scaled else X_train.values
        Xte = X_test_sc if use_scaled else X_test.values

        model.fit(Xtr, y_train)
        trained_models[name] = model

        y_pred = model.predict(Xte)
        y_proba = model.predict_proba(Xte)[:,1]

        f1 = f1_score(y_test, y_pred)*100

        results[name] = {
            'accuracy': accuracy_score(y_test,y_pred)*100,
            'f1': f1,
            'auc': roc_auc_score(y_test,y_proba)*100
        }

        joblib.dump(model, os.path.join(MODEL_DIR,f"{name.replace(' ','_')}.pkl"))

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name

    results['best_model'] = best_model_name

    rf = trained_models['Random Forest']
    fi = dict(zip(X.columns, rf.feature_importances_))
    results['feature_importance'] = fi

    top_features = sorted(fi.items(), key=lambda x:x[1], reverse=True)[:5]
    with open(os.path.join(MODEL_DIR,'top_features.json'),'w') as f:
        json.dump(top_features,f)

    with open(os.path.join(MODEL_DIR,'results.json'),'w') as f:
        json.dump(results,f)

    return results


if __name__ == '__main__':
    X,y = load_and_preprocess()
    train_models(X,y)