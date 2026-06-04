import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import warnings
warnings.filterwarnings('ignore')

import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

DATA_PATH = "PerInchDataWithLosses.csv"
MODEL_OUT  = "models/perInchModel.pkl"


# ─── Data Loading & Cleaning ─────────────────────────────────────────────────

def load_and_clean(path):
    df = pd.read_csv(path, encoding='utf-8-sig')
    df.columns = df.columns.str.strip()

    # Strip whitespace from all string columns (fixes "Philly Metro " trailing space)
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].str.strip()

    # Drop rows with missing or zero cost — not usable for training
    before = len(df)
    df = df.dropna(subset=['Cost'])
    df = df[df['Cost'] > 0].copy()
    print(f"Dropped {before - len(df)} invalid-cost rows ({len(df)} remain)")

    df['Cost'] = df['Cost'].astype(float)
    df['is_retail']     = (df['Property Type'] == 'Retail').astype(int)
    df['is_industrial'] = (df['Property Type'] == 'Industrial').astype(int)
    df['is_office']     = (df['Property Type'] == 'Office').astype(int)
    df['is_medical']    = (df['Property Type'] == 'Medical').astype(int)

    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def handle_outliers(df, target_col='Cost', iqr_multiplier=2.5):
    Q1, Q3 = df[target_col].quantile(0.25), df[target_col].quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - iqr_multiplier * IQR, Q3 + iqr_multiplier * IQR
    n = ((df[target_col] < lower) | (df[target_col] > upper)).sum()
    print(f"Outlier bounds: [${lower:.0f}, ${upper:.0f}] — {n} capped")
    df[target_col] = df[target_col].clip(lower=lower, upper=upper)
    return df


# ─── Feature Engineering ─────────────────────────────────────────────────────

def create_features(df):
    df = df.copy()

    # Acreage (r=0.95 with cost — most important predictor)
    df['log_acreage']         = np.log1p(df['Total Acreage'])
    df['sqrt_acreage']        = np.sqrt(df['Total Acreage'])
    df['log_acreage_squared'] = df['log_acreage'] ** 2
    df['acreage_squared']     = df['Total Acreage'] ** 2

    df['acreage_bin'] = pd.qcut(df['Total Acreage'], q=5, labels=False, duplicates='drop')
    acreage_33 = df['Total Acreage'].quantile(0.33)
    acreage_67 = df['Total Acreage'].quantile(0.67)
    df['is_small']  = (df['Total Acreage'] < acreage_33).astype(int)
    df['is_medium'] = ((df['Total Acreage'] >= acreage_33) & (df['Total Acreage'] < acreage_67)).astype(int)
    df['is_large']  = (df['Total Acreage'] > acreage_67).astype(int)

    # Snowfall (low correlation with cost but may interact with acreage)
    df['log_snowfall']           = np.log1p(df['Avg Snowfall (15-Year)'])
    df['snowfall_x_log_acreage'] = df['Avg Snowfall (15-Year)'] * df['log_acreage']
    df['snowfall_squared']       = df['Avg Snowfall (15-Year)'] ** 2

    return df


def create_regional_features(df):
    """Compute regional statistics from the training set and merge back in."""
    df = df.copy()
    stats = df.groupby('Property Region').agg(
        region_cost_mean=('Cost', 'mean'),
        region_acreage_mean=('Total Acreage', 'mean'),
        region_snowfall_mean=('Avg Snowfall (15-Year)', 'mean'),
    )
    df = df.merge(stats, on='Property Region', how='left')
    # Fill any unmapped regions with global means
    for col in ['region_cost_mean', 'region_acreage_mean', 'region_snowfall_mean']:
        df[col] = df[col].fillna(df[col].mean())
    return df, stats  # return stats so we can save them for inference


# ─── Model ───────────────────────────────────────────────────────────────────

CORE_FEATURES = [
    'log_acreage_squared', 'sqrt_acreage', 'acreage_bin', 'acreage_squared',
    'is_retail', 'is_industrial', 'is_office', 'is_medical',
    'is_small', 'is_medium', 'is_large',
    'snowfall_x_log_acreage', 'log_snowfall', 'snowfall_squared',
    'region_cost_mean', 'region_acreage_mean', 'region_snowfall_mean',
]
LOG_FEATURES = ['Total Acreage', 'Avg Snowfall (15-Year)']


def build_preprocessor(available_cols):
    num_feats = [f for f in CORE_FEATURES if f in available_cols]
    log_feats = [f for f in LOG_FEATURES if f in available_cols]

    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scale',   StandardScaler()),
    ])
    log_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('log',     FunctionTransformer(np.log1p, validate=False)),
        ('scale',   StandardScaler()),
    ])
    preprocessor = ColumnTransformer([
        ('num', num_pipe, num_feats),
        ('log', log_pipe, log_feats),
    ], remainder='drop')

    return preprocessor, num_feats + log_feats


def build_ensemble(preprocessor):
    base_models = [
        ('xgb', XGBRegressor(
            n_estimators=150, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            min_child_weight=3, random_state=42, n_jobs=1,
        )),
        ('lgb', LGBMRegressor(
            n_estimators=150, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            min_child_samples=5, random_state=42, verbosity=-1, n_jobs=1,
        )),
        ('rf', RandomForestRegressor(
            n_estimators=150, max_depth=5,
            min_samples_split=5, min_samples_leaf=3,
            random_state=42, n_jobs=1,
        )),
    ]
    stacking = StackingRegressor(
        estimators=base_models,
        final_estimator=Ridge(alpha=10.0),
        cv=5, passthrough=False, n_jobs=1,
    )
    return Pipeline([('prep', preprocessor), ('stack', stacking)])


# ─── Diagnostics ─────────────────────────────────────────────────────────────

def plot_diagnostics(model, X_test, y_test):
    y_pred = model.predict(X_test)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ax.scatter(y_test, y_pred, alpha=0.6, edgecolors='k', linewidths=0.4)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, 'r--', lw=2)
    ax.set_xlabel('Actual Cost ($)')
    ax.set_ylabel('Predicted Cost ($)')
    ax.set_title('Predicted vs Actual')
    r2 = r2_score(y_test, y_pred)
    ax.text(0.05, 0.93, f'R² = {r2:.3f}', transform=ax.transAxes,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    ax = axes[1]
    residuals = y_test - y_pred
    ax.scatter(y_pred, residuals, alpha=0.6, edgecolors='k', linewidths=0.4)
    ax.axhline(0, color='r', linestyle='--')
    ax.set_xlabel('Predicted Cost ($)')
    ax.set_ylabel('Residuals ($)')
    ax.set_title('Residual Plot')

    plt.tight_layout()
    plt.show()

    rmse = root_mean_squared_error(y_test, y_pred)
    mae  = mean_absolute_error(y_test, y_pred)
    print(f"  RMSE: ${rmse:.0f}")
    print(f"  MAE:  ${mae:.0f}")
    print(f"  R²:   {r2:.3f}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("PER-INCH CONTRACT COST PREDICTION MODEL")
    print("=" * 60)

    df = load_and_clean(DATA_PATH)
    df = handle_outliers(df, iqr_multiplier=3.0)
    df = create_features(df)
    df, regional_stats = create_regional_features(df)

    EXCLUDE = {
        'Cost', 'Customer', 'Property', 'Address', 'City', 'State', 'Zip',
        'HQ Region', 'Property Type', 'Property Region', 'log_acreage',
    }
    feature_cols = [c for c in df.columns if c not in EXCLUDE]

    X, y = df[feature_cols], df['Cost']
    print(f"\nFeatures: {len(feature_cols)}  |  Samples: {len(X)}")
    print(f"Cost range: ${y.min():.0f} – ${y.max():.0f}  |  Mean: ${y.mean():.0f}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ── Train ─────────────────────────────────────────────────────
    print("\nBuilding and training model...")
    preprocessor, used_features = build_preprocessor(df.columns.tolist())
    model = build_ensemble(preprocessor)
    model.fit(X_train, y_train)

    print("\nTest-set performance:")
    plot_diagnostics(model, X_test, y_test)

    # ── Cross-validation ──────────────────────────────────────────
    print("\nRunning 5-fold cross-validation on full dataset...")
    prep2, _ = build_preprocessor(df.columns.tolist())
    cv_model  = build_ensemble(prep2)
    cv_r2  = cross_val_score(cv_model, X, y, cv=5, scoring='r2')
    cv_mae = -cross_val_score(cv_model, X, y, cv=5, scoring='neg_mean_absolute_error')
    print(f"  CV R²  : {cv_r2.mean():.3f} ± {cv_r2.std():.3f}  (folds: {cv_r2.round(3)})")
    print(f"  CV MAE : ${cv_mae.mean():.0f} ± ${cv_mae.std():.0f}")

    # ── Example prediction ────────────────────────────────────────
    print("\nExample prediction — 10-acre Retail, Philly Metro, 21.2\" snowfall:")
    example = pd.DataFrame([{
        'Total Acreage':          10.0,
        'Avg Snowfall (15-Year)': 21.2,
        'Property Type':          'Retail',
        'Property Region':        'Philly Metro',
        'is_retail':     1, 'is_industrial': 0,
        'is_office':     0, 'is_medical':    0,
    }])
    example = create_features(example)
    # Apply saved regional stats for inference
    example = example.merge(
        regional_stats, left_on='Property Region', right_index=True, how='left'
    )
    for col in ['region_cost_mean', 'region_acreage_mean', 'region_snowfall_mean']:
        if col not in example.columns or example[col].isna().all():
            example[col] = regional_stats[col].mean()
    avail = [c for c in feature_cols if c in example.columns]
    print(f"  Predicted Cost: ${model.predict(example[avail])[0]:,.2f}")

    # ── Save ──────────────────────────────────────────────────────
    os.makedirs('models', exist_ok=True)
    model_config = {
        'model':          model,
        'feature_cols':   feature_cols,
        'regional_stats': regional_stats,
    }
    joblib.dump(model_config, MODEL_OUT)
    print(f"\n✅ Model saved to {MODEL_OUT}")

    return model, feature_cols, regional_stats


if __name__ == "__main__":
    main()
