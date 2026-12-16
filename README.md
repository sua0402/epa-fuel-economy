# 차량 특성으로 공인연비 예측하기

2024년 미국 EPA 차량 1,044건을 이용해 공인 복합연비(km/L)를 예측합니다. 같은 차량 분할과 같은 회귀 모델에서 전처리와 하이퍼파라미터를 바꾸며 평균 절대 오차(MAE)를 비교했습니다.

[Google Colab에서 노트북 열기](https://colab.research.google.com/github/sua0402/epa-fuel-economy/blob/main/fuel_economy.ipynb)

## Google Colab 실행 방법

1. 위 링크를 누릅니다. 링크가 열리지 않으면 이 저장소에서 `fuel_economy.ipynb`를 내려받고 [Colab](https://colab.research.google.com/)의 **파일 → 노트북 업로드**에서 엽니다.
2. **런타임 → 런타임 유형 변경**에서 Python 3과 CPU를 선택하고 새 런타임에 연결합니다. GPU는 필요 없습니다.
3. **런타임 → 모두 실행**을 선택합니다. 처음에는 실험에 사용한 scikit-learn 1.8.0을 준비합니다. 설치가 필요한 경우 인터넷 연결이 필요합니다. 이전에 다른 버전을 불러온 런타임에서 버전 충돌 안내가 뜨면 런타임을 다시 시작하고 모두 실행합니다.
4. 두 번째 코드 셀은 노트북에 압축한 원본 CSV를 복원하고 SHA-256으로 파일을 확인합니다. Google Drive 연결, 별도 CSV 업로드, 경로 수정이 필요 없습니다. 기본 Colab 환경에서 입력 경로는 `/content/epa_2024/EPA_2024_Fuel_Economy_Technology_164cols.csv`입니다.
5. 4단계에서 개발 825건, 테스트 219건이 나오는지 확인합니다. 6단계는 설정 24개를 각각 네 번 검증하므로 시간이 걸립니다. 각 조합이 끝날 때마다 검증 MAE가 출력됩니다.
6. 7단계에서 테스트 MAE와 오차 감소율을 확인합니다. 8단계에서는 검증 오차와 실제·예측 연비 그래프를 확인합니다. 왼쪽 파일 메뉴에서 `/content/epa_2024/results/`를 열면 결과를 내려받을 수 있습니다. 런타임을 삭제하면 이 폴더도 삭제됩니다.

## 저장소의 파일

| 파일 | 용도 |
|---|---|
| [fuel_economy.ipynb](fuel_economy.ipynb) | 데이터 복원부터 최종 평가와 그래프 출력까지 실행하는 Colab 노트북 |
| [EPA_2024_Fuel_Economy_Technology_164cols.csv](EPA_2024_Fuel_Economy_Technology_164cols.csv) | 노트북에 포함된 자료와 동일한 원본 1,978행, 164열, 약 1.87 MB |
| [run_experiment.py](run_experiment.py) | 같은 학습과 평가를 명령줄에서 실행하는 Python 코드 |
| [requirements.txt](requirements.txt) | Python 스크립트의 재현에 사용한 패키지 버전 |

## 실험 설계

- [미국 EPA의 자동차 연비 및 기술 자료](https://www.epa.gov/automotive-trends/explore-automotive-trends-data)에서 2024년형 자료를 사용했습니다. 가솔린·디젤 차량 중 외부 충전이 필요하지 않은 차량을 골랐습니다. 1,075건에서 입력값, 정답, 제조사 코드와 차명이 같은 31건을 제거했습니다.
- 정답은 `MFR_COMB_FE_LABEL`입니다. 미국식 MPG에 `1.609344 / 3.785411784`를 곱해 km/L로 바꿨습니다. 도심·고속도로 연비, 다른 복합연비 값, 배출량처럼 정답을 드러낼 수 있는 열을 제외하고 제원과 기술 정보 등 33개 열을 선택했습니다.
- 제조사 코드와 표준화한 차명을 묶어 개발셋과 테스트셋을 나눴습니다. 개발셋에서 그룹 4겹 교차검증을 수행했고 중앙값과 범주 인코더는 각 학습 폴드에서만 학습했습니다. 난수 시드는 42입니다.
- 같은 HistGradientBoostingRegressor를 사용했습니다. 피처 5개 그룹을 각각 빼 보고, 검증 MAE가 0.005 km/L 넘게 감소하면 제외하기로 했습니다. 이 기준을 충족한 그룹은 없었습니다. 이후 5개 하이퍼파라미터의 조합을 24개 추출해 비교했습니다.

## 실험 결과

| 단계 | 개발셋 4겹 검증 MAE (km/L) |
|---|---:|
| 기본 결측치 처리와 원핫 인코딩 | 0.464890 |
| 피처별 전처리 | 0.454819 |
| 파생변수 3개 추가 | 0.448030 |
| 하이퍼파라미터 조정 | 0.393283 |

최종 설정은 학습률 0.116709, 최대 반복 400회, 최대 리프 7개, 리프당 최소 표본 5개, L2 규제 0.251356입니다. 별도로 남겨둔 테스트 219건에서 기본 처리 MAE는 0.411215 km/L, 최종 MAE는 0.365045 km/L로 약 11.23% 감소했습니다. 205건의 오차가 1 km/L 이내였습니다. 이 결과는 2024년형 미국 차량의 공인 복합연비와 한 번의 그룹 분할에 해당합니다.

## 로컬 실행 방법

Python 3.12 환경에서 저장소 전체를 내려받아 압축을 풀고 터미널에서 `run_experiment.py`가 있는 폴더로 이동합니다. 원본 CSV는 스크립트와 같은 폴더에 원래 이름 그대로 둡니다.

```bash
python -m pip install -r requirements.txt
python run_experiment.py
```

로컬에서는 스크립트 옆의 `results/`에 결과가 생성됩니다. `stage_metrics.csv`에는 단계별 검증 점수, `ablations.csv`에는 피처 제외 실험, `tuning_trials.csv`에는 24개 설정, `test_predictions.csv`에는 차량별 예측값이 들어 있습니다. `results.json`에서 전체 요약을 확인할 수 있습니다. 그래프는 노트북에서 생성합니다.
