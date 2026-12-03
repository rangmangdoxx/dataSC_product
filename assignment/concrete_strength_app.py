"""CLI application that uses the saved concrete-strength model.

Run after the model script has created models/model.joblib:
    python assignment/concrete_strength_app.py
"""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

# The application is stored in assignment/, but the saved model is kept in
# the shared models/ folder at the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"

FEATURES = [
    ("Cement", "시멘트", "kg/m³"),
    ("Blast Furnace Slag", "고로슬래그", "kg/m³"),
    ("Fly Ash", "플라이애시", "kg/m³"),
    ("Water", "물", "kg/m³"),
    ("Superplasticizer", "고성능 감수제", "kg/m³"),
    ("Coarse Aggregate", "굵은 골재", "kg/m³"),
    ("Fine Aggregate", "잔골재", "kg/m³"),
    ("Age", "양생 기간", "일"),
]


def load_bundle() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "저장된 모델 파일을 찾을 수 없습니다. 먼저 프로젝트 루트에서 'python assignment/concrete_strength_model.py'를 실행해 주세요."
        )
    return joblib.load(MODEL_PATH)


def read_mix(label: str, bundle: dict) -> pd.DataFrame:
    values = {}
    print(f"\n[{label}] 배합 정보를 입력해 주세요.")
    for key, korean, unit in FEATURES:
        while True:
            raw = input(f"{korean} ({unit}): ").strip()
            try:
                value = float(raw)
                if value < 0:
                    print("0 이상의 숫자를 입력해 주세요.")
                    continue
                if key == "Age" and value < 1:
                    print("양생 기간은 1일 이상으로 입력해 주세요.")
                    continue
                values[key] = value
                break
            except ValueError:
                print("숫자로 입력해 주세요. 예: 250 또는 12.5")

    row = pd.DataFrame([values], columns=bundle["feature_names"])
    outside = []
    for key, _, unit in FEATURES:
        minimum = bundle["feature_min"][key]
        maximum = bundle["feature_max"][key]
        value = values[key]
        if value < minimum or value > maximum:
            outside.append(f"{key}: {minimum:g}~{maximum:g} {unit}")
    if outside:
        print("\n[주의] 다음 입력값은 학습 데이터의 관측 범위를 벗어났습니다.")
        for item in outside:
            print(" - " + item)
        print("이 범위 밖의 예측은 신뢰도가 낮을 수 있습니다.")
    return row


def predict_strength(bundle: dict, row: pd.DataFrame) -> float:
    return float(bundle["model"].predict(row)[0])


def feature_1_single_prediction(bundle: dict) -> None:
    print("\n=== 기능 1. 콘크리트 압축강도 예측 ===")
    row = read_mix("예측할 콘크리트", bundle)
    result = predict_strength(bundle, row)
    print(f"\n예상 압축강도: {result:.2f} MPa")


def feature_2_compare_mixes(bundle: dict) -> None:
    print("\n=== 기능 2. 두 배합의 압축강도 비교 ===")
    first = read_mix("배합 A", bundle)
    second = read_mix("배합 B", bundle)
    pred_a = predict_strength(bundle, first)
    pred_b = predict_strength(bundle, second)
    difference = abs(pred_a - pred_b)
    print("\n[비교 결과]")
    print(f"배합 A 예상 압축강도: {pred_a:.2f} MPa")
    print(f"배합 B 예상 압축강도: {pred_b:.2f} MPa")
    print(f"두 배합의 예상 강도 차이: {difference:.2f} MPa")
    if pred_a > pred_b:
        print("예측값 기준으로 배합 A의 강도가 더 높습니다.")
    elif pred_b > pred_a:
        print("예측값 기준으로 배합 B의 강도가 더 높습니다.")
    else:
        print("두 배합의 예측 강도가 같습니다.")


def feature_3_target_check(bundle: dict) -> None:
    print("\n=== 기능 3. 목표 압축강도 달성 여부 확인 ===")
    row = read_mix("확인할 콘크리트", bundle)
    while True:
        try:
            target = float(input("목표 압축강도 (MPa): ").strip())
            if target <= 0:
                print("0보다 큰 숫자를 입력해 주세요.")
                continue
            break
        except ValueError:
            print("숫자로 입력해 주세요. 예: 30")

    result = predict_strength(bundle, row)
    gap = result - target
    print(f"\n예상 압축강도: {result:.2f} MPa")
    print(f"목표 압축강도: {target:.2f} MPa")
    if gap >= 0:
        print(f"예측값이 목표보다 {gap:.2f} MPa 높습니다.")
        print("[예측상] 목표 강도에 도달했습니다.")
    else:
        print(f"예측값이 목표보다 {abs(gap):.2f} MPa 낮습니다.")
        print("[예측상] 목표 강도에 도달하지 못했습니다.")


def main() -> None:
    try:
        bundle = load_bundle()
    except Exception as exc:
        print(f"모델을 불러오지 못했습니다: {exc}")
        return

    print("=" * 54)
    print("콘크리트 배합 기반 압축강도 예측 프로그램")
    print("=" * 54)
    print(f"사용 모델: {bundle.get('model_name', '저장된 회귀 모델')}")
    print("※ 교육용 예측 프로그램입니다. 실제 구조물의 배합·시공·안전 판정을 대신하지 않습니다.")

    while True:
        print("\n원하는 기능을 선택하세요.")
        print("1. 콘크리트 압축강도 예측")
        print("2. 두 배합의 예상 강도 비교")
        print("3. 목표 압축강도 달성 여부 확인")
        print("0. 프로그램 종료")
        choice = input("선택: ").strip()

        try:
            if choice == "1":
                feature_1_single_prediction(bundle)
            elif choice == "2":
                feature_2_compare_mixes(bundle)
            elif choice == "3":
                feature_3_target_check(bundle)
            elif choice == "0":
                print("프로그램을 종료합니다.")
                break
            else:
                print("1, 2, 3, 0 중에서 선택해 주세요.")
        except (KeyboardInterrupt, EOFError):
            print("\n입력이 취소되었습니다. 처음 메뉴로 돌아갑니다.")
        except Exception as exc:
            print(f"기능 실행 중 오류가 발생했습니다: {exc}")


if __name__ == "__main__":
    main()
