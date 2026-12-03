# 콘크리트 배합 기반 압축강도 예측 프로그램

## 1. 프로젝트 소개

콘크리트 배합 재료의 양과 양생 기간을 입력하여 압축강도(MPa)를 예측하는 회귀 기반 CLI 응용 소프트웨어입니다.

- `model.py`: 데이터 확인, 알고리즘 비교, 하이퍼파라미터 튜닝, 평가, 모델 저장
- `models/model.joblib`: 학습된 모델과 입력 특성·평가 정보가 저장되는 파일 (`model.py` 실행 시 생성)
- `app.py`: 저장된 모델을 불러와 3가지 기능 제공
- `download_data.py`: 공개 데이터셋 자동 다운로드

## 2. 데이터셋

- 이름: Concrete Compressive Strength
- 출처: UCI Machine Learning Repository, ID 165
- 원저자: I-Cheng Yeh (1998)
- 데이터: 1,030개 관측치, 8개 수치형 입력 변수, 1개 수치형 예측 변수
- 예측 대상: Concrete compressive strength (MPa)
- 공식 페이지: https://archive.ics.uci.edu/dataset/165/concrete-compressive-strength
- DOI: https://doi.org/10.24432/C5PK67
- 라이선스: CC BY 4.0

다운로드 스크립트는 공식 UCI 압축파일을 먼저 시도하고, 실패할 때 공개 CSV 미러를 대체 경로로 사용합니다. 제출 전 데이터 출처를 보고서에 표시하세요.

## 3. 입력 변수

| 원본 변수 | 의미 | 단위 |
|---|---|---|
| Cement | 시멘트 | kg/m³ |
| Blast Furnace Slag | 고로슬래그 | kg/m³ |
| Fly Ash | 플라이애시 | kg/m³ |
| Water | 물 | kg/m³ |
| Superplasticizer | 고성능 감수제 | kg/m³ |
| Coarse Aggregate | 굵은 골재 | kg/m³ |
| Fine Aggregate | 잔골재 | kg/m³ |
| Age | 양생 기간 | day |
| Concrete compressive strength | 압축강도 (예측 대상) | MPa |

## 4. 실행 방법 (macOS 기준)

처음 한 번만 아래 순서로 환경을 준비합니다. VS Code에서 이 프로젝트 폴더를 연 뒤 터미널을 열어 실행하세요.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 1단계: 모델 학습 및 저장

```bash
python model.py
```

처음 실행하면 데이터셋을 자동으로 내려받습니다. 학습이 끝나면 다음 파일이 생성됩니다.

- `models/model.joblib`: 학습된 모델
- `reports/model_comparison.csv`: 알고리즘별 교차검증 점수
- `reports/training_summary.json`: 최종 평가 결과와 학습 정보

### 2단계: 응용 프로그램 실행

```bash
python app.py
```

화면에서 1, 2, 3 중 기능을 선택하면 됩니다. 종료는 0입니다.

## 5. 프로그램의 3가지 기능

1. **압축강도 예측**: 하나의 배합 정보를 입력하여 예상 압축강도를 계산합니다.
2. **배합별 강도 비교**: 두 배합의 예측값과 차이를 비교합니다.
3. **목표 강도 달성 여부 확인**: 배합과 목표 강도를 입력하여 예측값이 목표에 도달하는지 확인합니다.

## 6. 모델 학습 및 평가 방법

- 학습/테스트 분할: 80% / 20%, `random_state=42`
- 학습 데이터 내 5-fold 교차검증으로 기본 알고리즘을 비교합니다.
- Linear Regression, Decision Tree, Random Forest, Extra Trees, Gradient Boosting을 비교합니다.
- Random Forest는 RandomizedSearchCV로 하이퍼파라미터를 탐색합니다.
- 교차검증 평균 R²가 가장 높은 모델을 선택한 뒤, 별도로 보류한 테스트 데이터에서 최종 평가합니다.
- 지표: R², MAE(MPa), RMSE(MPa)

**회귀 문제에서 R²는 분류 문제의 정확도(accuracy)와 다른 지표입니다.** 과제 안내의 '정확도 80%'를 R² 0.80 이상이라는 의미로 해석할 수 있는지 담당 교수자에게 확인하는 것이 좋습니다. 코드에서는 참고 기준으로 R² 0.80을 표시합니다.

## 7. 해석상 주의사항

- 프로그램 결과는 공개 데이터에 기반한 교육용 추정치이며, 실제 콘크리트 품질시험이나 구조 안전성 검토를 대체하지 않습니다.
- 학습 데이터 범위 밖의 입력값은 예측 신뢰도가 낮을 수 있으며 프로그램에서 경고합니다.
- 일반적인 무작위 분할 점수는 학습 데이터와 유사한 배합을 포함할 수 있습니다. 새로운 배합 설계로 일반화되는 성능과는 차이가 있을 수 있습니다.
- joblib 파일은 신뢰할 수 있는 출처에서 생성한 것만 불러오세요.

## 8. 참고문헌

Yeh, I.-C. (1998). *Modeling of strength of high-performance concrete using artificial neural networks*. Cement and Concrete Research, 28(12), 1797–1808. Dataset distributed via UCI Machine Learning Repository: https://doi.org/10.24432/C5PK67.
