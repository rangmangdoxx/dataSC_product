"""Train and save a concrete compressive-strength regression model.

Run from the project root folder:
    python assignment/concrete_strength_model.py

The script downloads the public UCI dataset if it is not already present,
compares several regressors, tunes a Random Forest, evaluates on a held-out
test set, and saves the selected model with joblib.
"""
from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeRegressor

# This file lives in assignment/, while shared data/model/report folders live
# at the project root. Add the project root so download_data.py can be imported
# when this script is launched as `python assignment/concrete_strength_model.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from download_data import CSV_PATH, ROOT, XLS_PATH, download_dataset

RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET_R2 = 0.80

FEATURES = [
    "Cement",
    "Blast Furnace Slag",
    "Fly Ash",
    "Water",
    "Superplasticizer",
    "Coarse Aggregate",
    "Fine Aggregate",
    "Age",
]
TARGET = "Concrete compressive strength"

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_PATH = MODEL_DIR / "model.joblib"
METRICS_PATH = REPORT_DIR / "model_comparison.csv"
SUMMARY_PATH = REPORT_DIR / "training_summary.json"


def load_data() -> pd.DataFrame:
    """Read the local CSV/XLS file and standardize column names."""
    if not CSV_PATH.exists() and not XLS_PATH.exists():
        download_dataset()

    if CSV_PATH.exists():
        # The official columns are comma-separated; sep=None also handles a
        # semicolon-delimited copy if the user downloaded one manually.
        try:
            df = pd.read_csv(CSV_PATH, sep=None, engine="python")
            if df.shape[1] == 1:
                df = pd.read_csv(CSV_PATH, sep=";")
        except Exception:
            df = pd.read_csv(CSV_PATH, sep=";")
    else:
        df = pd.read_excel(XLS_PATH)

    df.columns = [str(col).replace("\ufeff", "").strip() for col in df.columns]
    # Normalize a common spelling variation in copied CSV files.
    rename_map = {
        "Age (day)": "Age",
        "Age (days)": "Age",
        "Concrete compressive strength (MPa)": TARGET,
    }
    df = df.rename(columns=rename_map)

    # The original UCI XLS file uses long headers that include component
    # numbers and units. Convert both those headers and shortened CSV headers
    # into one consistent set of feature names.
    prefix_map = {
        "cement": "Cement",
        "blast furnace slag": "Blast Furnace Slag",
        "fly ash": "Fly Ash",
        "water": "Water",
        "superplasticizer": "Superplasticizer",
        "coarse aggregate": "Coarse Aggregate",
        "fine aggregate": "Fine Aggregate",
        "age": "Age",
        "concrete compressive strength": TARGET,
    }
    normalized_columns = {}
    for column in df.columns:
        lowered = str(column).strip().lower()
        matched_name = next(
            (standard for prefix, standard in prefix_map.items() if lowered.startswith(prefix)),
            column,
        )
        normalized_columns[column] = matched_name
    df = df.rename(columns=normalized_columns)

    missing = [col for col in FEATURES + [TARGET] if col not in df.columns]
    if missing:
        raise ValueError(
            "데이터 열 이름이 예상과 다릅니다. 누락된 열: " + ", ".join(missing)
            + "\n공식 Concrete Compressive Strength 데이터셋을 사용했는지 확인해 주세요."
        )

    df = df[FEATURES + [TARGET]].copy()
    for col in FEATURES + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    before = len(df)
    df = df.dropna().reset_index(drop=True)
    if len(df) != before:
        warnings.warn(f"결측/문자 데이터 {before - len(df)}행을 제외했습니다.")

    if len(df) < 100:
        raise ValueError(f"학습 데이터가 너무 적습니다: {len(df)}행")

    return df


def train_and_save() -> dict:
    print("=" * 62)
    print("콘크리트 압축강도 예측 모델 학습")
    print("=" * 62)

    df = load_data()
    X = df[FEATURES]
    y = df[TARGET]

    print(f"데이터 행 수: {len(df):,}개")
    print(f"입력 특성 수: {len(FEATURES)}개")
    print(f"결측값 수: {int(df[FEATURES + [TARGET]].isna().sum().sum())}개")
    print("데이터 분할: 학습 80%, 테스트 20% (random_state=42)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Baseline model comparison uses training data only.
    candidates = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE, max_depth=8),
        "Random Forest (기본)": RandomForestRegressor(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }

    comparison_rows: list[dict] = []
    candidate_estimators = {}

    print("\n[1/2] 기본 알고리즘 비교 중...")
    for name, estimator in candidates.items():
        scores = cross_val_score(estimator, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)
        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores, ddof=1))
        comparison_rows.append(
            {"모델": name, "5-fold CV R2 평균": mean_score, "CV R2 표준편차": std_score}
        )
        candidate_estimators[name] = (mean_score, estimator)
        print(f"  - {name}: CV R2 = {mean_score:.4f} (±{std_score:.4f})")

    # Hyperparameter tuning on the training partition only.
    print("\n[2/2] Random Forest 하이퍼파라미터 튜닝 중...")
    random_forest = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    param_distributions = {
        "n_estimators": [150, 250, 350, 450],
        "max_depth": [None, 8, 12, 16, 24],
        "min_samples_split": [2, 4, 6, 8],
        "min_samples_leaf": [1, 2, 3],
        "max_features": [0.7, 0.85, 1.0],
    }
    search = RandomizedSearchCV(
        estimator=random_forest,
        param_distributions=param_distributions,
        n_iter=12,
        scoring="r2",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=0,
        refit=True,
    )
    search.fit(X_train, y_train)
    tuned_score = float(search.best_score_)
    comparison_rows.append(
        {"모델": "Random Forest (튜닝)", "5-fold CV R2 평균": tuned_score, "CV R2 표준편차": np.nan}
    )
    candidate_estimators["Random Forest (튜닝)"] = (tuned_score, search.best_estimator_)
    print(f"  - 튜닝 완료: CV R2 = {tuned_score:.4f}")
    print(f"  - 최적 파라미터: {search.best_params_}")

    # Pick the highest CV score. The test set is not used for model selection.
    selected_name, (selected_cv_score, selected_model) = max(
        candidate_estimators.items(), key=lambda item: item[1][0]
    )
    selected_model.fit(X_train, y_train)
    predictions = selected_model.predict(X_test)

    test_r2 = float(r2_score(y_test, predictions))
    test_mae = float(mean_absolute_error(y_test, predictions))
    test_rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))

    comparison = pd.DataFrame(comparison_rows).sort_values(
        "5-fold CV R2 평균", ascending=False
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(METRICS_PATH, index=False, encoding="utf-8-sig")

    bundle = {
        "model": selected_model,
        "model_name": selected_name,
        "feature_names": FEATURES,
        "target_name": TARGET,
        "metrics": {
            "test_r2": test_r2,
            "test_mae_mpa": test_mae,
            "test_rmse_mpa": test_rmse,
            "cv_r2_mean": float(selected_cv_score),
            "target_r2": TARGET_R2,
            "target_reached": bool(test_r2 >= TARGET_R2),
        },
        "feature_min": X.min().to_dict(),
        "feature_max": X.max().to_dict(),
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "dataset_rows": int(len(df)),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "best_random_forest_params": search.best_params_,
    }
    joblib.dump(bundle, MODEL_PATH)

    summary = {
        "dataset": "UCI Concrete Compressive Strength (Yeh, 1998)",
        "dataset_rows": int(len(df)),
        "feature_names": FEATURES,
        "target_name": TARGET,
        "selected_model": selected_name,
        "selected_cv_r2_mean": float(selected_cv_score),
        "test_metrics": bundle["metrics"],
        "best_random_forest_params": search.best_params_,
        "trained_at": bundle["trained_at"],
        "note": "R2 is used as the regression performance metric; it is not classification accuracy.",
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 62)
    print("학습 및 평가 완료")
    print("=" * 62)
    print(f"선택 모델: {selected_name}")
    print(f"테스트 R²: {test_r2:.4f}")
    print(f"테스트 MAE: {test_mae:.3f} MPa")
    print(f"테스트 RMSE: {test_rmse:.3f} MPa")
    if test_r2 >= TARGET_R2:
        print("[참고 기준 충족] 테스트 R²가 0.80 이상입니다.")
    else:
        print("[참고 기준 미달] 테스트 R²가 0.80 미만입니다. 데이터 분할/튜닝을 추가 검토해야 합니다.")
    print(f"모델 저장 위치: {MODEL_PATH.relative_to(ROOT)}")
    print(f"비교표 저장 위치: {METRICS_PATH.relative_to(ROOT)}")
    print(f"평가 요약 저장 위치: {SUMMARY_PATH.relative_to(ROOT)}")

    return bundle


if __name__ == "__main__":
    train_and_save()
