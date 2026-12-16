"""EPA 2024 차량 특성으로 공인 복합연비를 예측한다."""

import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SOURCE = ROOT / "EPA_2024_Fuel_Economy_Technology_164cols.csv"
import json, time, hashlib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import (
    GroupShuffleSplit,
    GroupKFold,
    ParameterSampler,
    cross_validate,
)
from sklearn.metrics import mean_absolute_error
from scipy.stats import loguniform

# 표본 분할과 무작위 탐색이 매번 같은 조합을 쓰도록 난수 시드를 고정한다.
SEED = 42
# 미국식 1마일과 1갤런을 각각 km와 L로 환산한다.
MPG_TO_KML = 1.609344 / 3.785411784
# 공인연비나 배출량을 입력에서 제외하고 예측 시점에 알 수 있는 33개 열만 선택한다.
MAP = {
    "MFR_DIVISION_SHORT_NM": "make",
    "CARLINE_CLASS_DESC": "vehicle_class",
    "TRANS_TYPE_DESC": "transmission",
    "DRIVE_SYSTEM_DESC": "drive",
    "TRANS_LOCKUP_YN": "lockup",
    "TRANS_CREEPER_GEAR_YN": "creeper",
    "TOTAL_NUM_TRANS_GEARS": "gears",
    "EMSys (Stop/Start Sys) Cd": "stop_start",
    "FUEL_USAGE_DESC": "fuel",
    "CAFE Base Level Inertia Weight": "test_weight_lb",
    "BASIC_FUEL_METERING_REL8": "injection",
    "HYBRID_YN": "hybrid",
    "LEAN_BURN_STRATEGY_YN": "lean_burn",
    "NUM_CYLINDRS_ROTORS": "cylinders",
    "ENG_TYPE_DESC": "engine_type",
    "ENG_DISPL": "displacement_l",
    "ENG_RATED_HP": "horsepower",
    "NUM_INLET_VALVE_PER_CYLNDR": "inlet_valves",
    "NUM_EXH_VALVE_PER_CYLNDR": "exhaust_valves",
    "AIR_ASPIRATION_METH_DESC": "aspiration",
    "CYLNDR_DEACTIVATION_YN": "cylinder_deactivation",
    "Var Valve Timing?": "valve_timing",
    "Var Valve Lift?": "valve_lift",
    "EGR_YN": "egr",
    "COOLED_EGR_YN": "cooled_egr",
    "EGR_TYPE_DESC": "egr_type",
    "CAMLESS_VALVETRAIN_YN": "camless",
    "AVG_PASSENGER_VOL": "passenger_volume",
    "AVG_LUGGAGE_VOL": "cargo_volume",
    "Battery Type Desc": "battery_type",
    "Ttl Volt Batt Pk": "battery_voltage",
    "Regen Braking Type Desc": "regen_type",
    "Mech Variable Compress Ratio": "variable_compression",
}
# 수치형 열은 문자열로 입력된 값까지 숫자로 변환한다.
NUM = [
    "gears",
    "test_weight_lb",
    "cylinders",
    "displacement_l",
    "horsepower",
    "inlet_valves",
    "exhaust_valves",
    "passenger_volume",
    "cargo_volume",
    "battery_voltage",
]
BIN = [
    "lockup",
    "creeper",
    "stop_start",
    "hybrid",
    "lean_burn",
    "cylinder_deactivation",
    "valve_timing",
    "valve_lift",
    "egr",
    "cooled_egr",
    "camless",
    "variable_compression",
]


class Features(BaseEstimator, TransformerMixin):
    def __init__(self, mode="basic", drop=()):
        self.mode = mode
        self.drop = drop

    def _base(self, X):
        # 일부 범주에는 NA가 실제 코드일 수 있어 빈 문자열만 결측으로 바꾼다.
        X = X.copy().replace("", np.nan)
        for c in NUM:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        return X

    def fit(self, X, y=None):
        X = self._base(X)
        # 검증 차량의 정보가 섞이지 않도록 학습 폴드 안에서만 차종별 중앙값을 구한다.
        self.volume_medians_ = {}
        for c in ["passenger_volume", "cargo_volume"]:
            self.volume_medians_[c] = X.groupby("vehicle_class")[c].median().to_dict()
        return self

    def transform(self, X):
        X = self._base(X)
        if self.mode != "basic":
            # 실내와 적재 공간은 차종별 중앙값으로 채우고 원래 값이 비었는지도 표시한다.
            for c in ["passenger_volume", "cargo_volume"]:
                X[c + "_missing"] = X[c].isna().astype(int)
                X[c] = X[c].fillna(X["vehicle_class"].map(self.volume_medians_[c]))
            # 구동용 배터리가 필요 없는 차량과 하이브리드의 정보 누락을 구분한다.
            for c in ["battery_type", "regen_type"]:
                X[c] = X[c].where(
                    X[c].notna(), np.where(X["hybrid"].eq("N"), "not_applicable", "unknown")
                )
            # 구동용 배터리 전압을 보정하기 전에 원본 결측 여부를 남긴다.
            X["battery_voltage_missing"] = X["battery_voltage"].isna().astype(int)
            X.loc[X["hybrid"].eq("N") & X["battery_voltage"].isna(), "battery_voltage"] = 0
            # EGR 미장착과 장착 여부는 알지만 종류가 빠진 경우를 분리한다.
            X["egr_type"] = X["egr_type"].where(
                X["egr_type"].notna(), np.where(X["egr"].eq("N"), "not_applicable", "unknown")
            )
            # 무단변속기의 단수는 일반 변속기의 단수와 비교하기 어려워 CVT 여부를 별도로 표시한다.
            X["is_cvt"] = (
                X["transmission"]
                .str.contains("Continuously", case=False, na=False)
                .astype(int)
            )
            X.loc[X["is_cvt"].eq(1), "gears"] = np.nan
            # 두 과급기를 함께 사용하는 차량도 표현할 수 있도록 각각 이진 변수로 바꾼다.
            X["has_turbo"] = (
                X["aspiration"].str.contains("Turbo", case=False, na=False).astype(int)
            )
            X["has_supercharger"] = (
                X["aspiration"].str.contains("Supercharged", case=False, na=False).astype(int)
            )
            X["aspiration_other"] = X["aspiration"].eq("Other").astype(int)
            X = X.drop(columns="aspiration")
            # 장치 유무는 1과 0으로 변환하고 미기재 값은 나중에 처리한다.
            for c in BIN:
                X[c] = X[c].map({"Y": 1.0, "N": 0.0})
            # 시험중량의 단위를 파운드에서 kg으로 통일한다.
            X["test_weight_kg"] = X.pop("test_weight_lb") * 0.45359237
        if self.mode == "engineered":
            # 마력과 배기량의 절대값 외에 상대적인 엔진 특성을 나타내는 비율 세 개를 만든다.
            X["hp_per_tonne"] = X["horsepower"] / (X["test_weight_kg"] / 1000)
            X["hp_per_litre"] = X["horsepower"] / X["displacement_l"].replace(0, np.nan)
            X["litre_per_cylinder"] = X["displacement_l"] / X["cylinders"].replace(0, np.nan)
        # 제외 실험에서만 지정한 그룹을 제거한다. 나머지 입력은 동일하게 유지한다.
        return X.drop(columns=list(self.drop), errors="ignore")


def make_pipeline(mode="basic", drop=(), params=None):
    # 차종별 중앙값을 구할 수 없는 수치도 해당 학습 폴드 전체의 중앙값으로 채운다.
    num = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True))])
    # 검증 시 처음 나타난 제조사나 차종 때문에 인코딩이 중단되지 않게 한다.
    cat = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    prep = ColumnTransformer(
        [
            ("num", num, lambda X: X.select_dtypes(include="number").columns.tolist()),
            ("cat", cat, lambda X: X.select_dtypes(exclude="number").columns.tolist()),
        ]
    )
    # 단계별 전처리를 비교할 때는 학습 설정을 고정해 전처리 효과를 분리한다.
    p = {
        "learning_rate": 0.1,
        "max_iter": 100,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 0.0,
        "early_stopping": False,
        "random_state": SEED,
    }
    if params:
        p.update(params)
    # 전처리와 모델을 묶어 교차검증 때마다 학습 폴드에서 새로 적합한다.
    return Pipeline(
        [
            ("features", Features(mode, drop)),
            ("preprocess", prep),
            ("model", HistGradientBoostingRegressor(**p)),
        ]
    )


def evaluate(label, mode, drop=(), params=None):
    p = make_pipeline(mode, drop, params)
    # 모든 단계에 동일한 그룹 분할을 적용해 폴드 난이도 차이를 줄인다.
    r = cross_validate(
        p,
        Xdev,
        ydev,
        cv=folds,
        scoring="neg_mean_absolute_error",
        return_train_score=True,
        n_jobs=1,
    )
    # scikit-learn이 반환하는 음수 MAE의 부호를 바꿔 km/L 기준 오차로 기록한다.
    row = {
        "stage": label,
        "mode": mode,
        "drop": list(drop),
        "cv_mae": float(-r["test_score"].mean()),
        "cv_std": float(r["test_score"].std()),
        "train_mae": float(-r["train_score"].mean()),
        "fold_mae": (-r["test_score"]).tolist(),
    }
    print(f"{label:<22} 검증 MAE {row['cv_mae']:.6f} km/L", flush=True)
    return row


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    # 저장소의 데이터가 실험 원본과 일치하는지 먼저 확인한다.
    assert (
        hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        == "7064184ae464d2ff6b1bfdaa27a1c95b40ce9eaf7bfcb07e92a866e74a68cf10"
    ), "원본 CSV를 확인하세요."
    start = time.time()
    # 빈칸은 전처리기에서 변수의 의미에 따라 처리하므로 원본 표기를 먼저 보존한다.
    raw = pd.read_csv(SOURCE, keep_default_na=False)
    # 연비 단위가 같은 가솔린·디젤 차량을 고르고 외부 충전이 필요한 차량은 제외한다.
    mask = (
        (raw["FE_UNIT"] == "MPG")
        & raw["FUEL_USAGE"].isin(["G", "GP", "GPR", "GM", "DU"])
        & (raw["DRIVE_SOURCE"] == "C")
        & (
            (raw["HYBRID_YN"] == "N")
            | (raw["HYBRID_YN"] == "Y") & (raw["OFF_BOARD_CHARGE_CAPABLE_YN"] == "N")
        )
    )
    d = raw.loc[mask].copy()
    filtered = len(d)
    # 입력값, 정답, 제조사 코드와 차명이 모두 같은 중복 기록만 제거한다.
    dedup_cols = list(MAP) + ["MFR_COMB_FE_LABEL", "CAFE Mfr Code", "CARLINE_NAME"]
    d = d.drop_duplicates(dedup_cols).reset_index(drop=True)
    X = d[list(MAP)].rename(columns=MAP)
    # 표시 복합연비를 km/L로 환산해 연속형 정답으로 사용한다.
    y = pd.to_numeric(d["MFR_COMB_FE_LABEL"]) * MPG_TO_KML
    # 같은 제조사와 차명의 차량은 반드시 같은 쪽에 배정한다.
    groups = d["CAFE Mfr Code"].astype(str) + "::" + d["CARLINE_NAME"].str.upper().str.strip()
    # 그룹의 약 20%를 마지막 평가에만 쓰기 위해 따로 보관한다.
    dev, test = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, groups)
    )
    Xdev = X.iloc[dev]
    ydev = y.iloc[dev]
    gdev = groups.iloc[dev]
    Xtest = X.iloc[test]
    ytest = y.iloc[test]
    # 개발 데이터와 테스트 데이터에 같은 차량 그룹이 섞이지 않았는지 검사한다.
    assert set(gdev).isdisjoint(set(groups.iloc[test]))
    # 개발 데이터만 네 묶음으로 나누고 학습·검증 그룹의 중복 여부도 확인한다.
    folds = list(
        GroupKFold(n_splits=4, shuffle=True, random_state=SEED).split(Xdev, ydev, gdev)
    )
    for tr, va in folds:
        assert set(gdev.iloc[tr]).isdisjoint(set(gdev.iloc[va]))
    metadata = {
        "raw_rows": len(raw),
        "raw_cols": len(raw.columns),
        "filtered_rows": filtered,
        "clean_rows": len(d),
        "duplicates_removed": filtered - len(d),
        "raw_candidate_features": len(MAP),
        "dev_rows": len(dev),
        "test_rows": len(test),
        "groups": groups.nunique(),
        "dev_groups": gdev.nunique(),
        "test_groups": groups.iloc[test].nunique(),
        "target_kml_min": float(y.min()),
        "target_kml_max": float(y.max()),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "seed": SEED,
        "sklearn_version": __import__("sklearn").__version__,
        "mpg_to_kml": MPG_TO_KML,
    }
    print("원본", raw.shape, "선별 후", filtered, "중복 제거 후", len(d))
    print("개발", len(dev), "테스트", len(test), "입력 피처", len(MAP))
    X.replace("", np.nan).isna().mean().sort_values(ascending=False).to_csv(
        OUT / "missing_rates.csv"
    )

    # 전처리와 파생변수를 순서대로 추가해 검증 MAE를 비교한다.
    stages = [
        evaluate("basic", "basic"),
        evaluate("semantic", "semantic"),
        evaluate("engineered", "engineered"),
    ]
    current = min(stages, key=lambda r: r["cv_mae"])
    mode = current["mode"]
    drops = []
    ablations = []
    # 드문 기술, 밸브, 공간, 배터리, 제조사 정보를 한 그룹씩만 빼고 다시 평가한다.
    for name, cols in [
        ("rare_technology", ["creeper", "lean_burn", "camless", "variable_compression"]),
        ("valve_counts", ["inlet_valves", "exhaust_valves"]),
        (
            "cabin_volumes",
            [
                "passenger_volume",
                "cargo_volume",
                "passenger_volume_missing",
                "cargo_volume_missing",
            ],
        ),
        (
            "battery_details",
            ["battery_type", "battery_voltage", "battery_voltage_missing", "regen_type"],
        ),
        ("manufacturer", ["make"]),
    ]:
        r = evaluate("drop_" + name, mode, tuple(cols))
        r["group"] = name
        ablations.append(r)
        # 검증 MAE가 0.005 km/L 넘게 낮아진 후보 중 가장 나은 그룹 하나만 제외한다.
        if r["cv_mae"] < current["cv_mae"] - 0.005 and (
            not drops or r["cv_mae"] < best_drop["cv_mae"]
        ):
            drops = cols
            best_drop = r
    if drops:
        stages.append(dict(best_drop, stage="selected"))
        current = stages[-1]
    else:
        stages.append(dict(current, stage="selected", drop=[]))
    print("추가로 제외한 피처", drops if drops else "없음")

    # 학습률과 L2 규제는 로그 간격으로, 정수형 파라미터는 지정한 후보에서 뽑는다.
    distributions = {
        "learning_rate": loguniform(0.025, 0.15),
        "max_iter": [150, 250, 400],
        "max_leaf_nodes": [7, 15, 23, 31],
        "min_samples_leaf": [5, 10, 20, 30],
        "l2_regularization": loguniform(0.01, 10),
    }
    trials = []
    best_params = None
    best_score = current["cv_mae"]
    # 같은 네 폴드에서 24개 조합을 평가한다. 테스트 데이터는 탐색에 사용하지 않는다.
    for i, p in enumerate(ParameterSampler(distributions, n_iter=24, random_state=SEED)):
        p = {
            k: float(v) if isinstance(v, (np.floating, float)) else int(v)
            for k, v in p.items()
        }
        r = evaluate("tune_" + str(i + 1), mode, tuple(drops), p)
        r["params"] = p
        trials.append(r)
        # 기존 설정보다 검증 MAE가 낮을 때만 최적 설정을 갱신한다.
        if r["cv_mae"] < best_score:
            best_score = r["cv_mae"]
            best_params = p
    print("선택한 설정", best_params)
    print("검증 MAE", round(best_score, 6))

    # 선택한 설정으로 개발 데이터 825건 전체를 다시 학습한다.
    best_model = make_pipeline(mode, tuple(drops), best_params)
    best_model.fit(Xdev, ydev)
    tuned = min(trials, key=lambda r: r["cv_mae"]) if best_params else current
    stages.append(dict(tuned, stage="tuned", params=best_params or {}))
    # 전처리별 결과와 24개 설정의 점수를 파일로 저장해 어떤 선택을 했는지 확인할 수 있게 한다.
    pd.DataFrame(
        [
            {
                **r,
                "fold_mae": json.dumps(r["fold_mae"]),
                "params": json.dumps(r.get("params", {})),
            }
            for r in stages
        ]
    ).to_csv(OUT / "stage_metrics.csv", index=False)
    pd.DataFrame([{**r, "params": json.dumps(r["params"])} for r in trials]).to_csv(
        OUT / "tuning_trials.csv", index=False
    )
    pd.DataFrame(ablations).to_csv(OUT / "ablations.csv", index=False)
    # 모든 선택을 끝낸 뒤 보관한 테스트셋에서 최종 모델과 기본 처리를 비교한다.
    pred = best_model.predict(Xtest)
    baseline = make_pipeline("basic")
    baseline.fit(Xdev, ydev)
    basepred = baseline.predict(Xtest)
    medianpred = np.full(len(ytest), ydev.median())
    result = {
        "metadata": metadata,
        "stages": stages,
        "ablations": ablations,
        "best_params": best_params
        or {
            "learning_rate": 0.1,
            "max_iter": 100,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
            "l2_regularization": 0.0,
        },
        "selected_mode": mode,
        "selected_drop": drops,
        "test_mae": float(mean_absolute_error(ytest, pred)),
        "basic_test_mae": float(mean_absolute_error(ytest, basepred)),
        "median_test_mae": float(mean_absolute_error(ytest, medianpred)),
        "encoded_features": best_model.named_steps["preprocess"]
        .get_feature_names_out()
        .tolist(),
        "elapsed_seconds": time.time() - start,
    }
    # 기본 처리의 테스트 오차를 분모로 삼아 상대적인 오차 감소율을 계산한다.
    result["improvement_pct"] = (1 - result["test_mae"] / result["basic_test_mae"]) * 100
    result["within_one_kml_pct"] = float(np.mean(np.abs(ytest - pred) <= 1) * 100)
    # 차량별 실제값과 예측값을 남겨 큰 오차와 하이브리드 여부에 따른 차이를 확인한다.
    testout = pd.DataFrame(
        {
            "group": groups.iloc[test].values,
            "actual_kml": ytest.values,
            "predicted_kml": pred,
            "basic_pred_kml": basepred,
            "abs_error": np.abs(ytest - pred),
            "vehicle_class": Xtest["vehicle_class"].values,
            "hybrid": Xtest["hybrid"].values,
        }
    )
    testout.to_csv(OUT / "test_predictions.csv", index=False)
    testout.groupby("hybrid").agg(n=("abs_error", "size"), mae=("abs_error", "mean")).to_csv(
        OUT / "subgroup_errors.csv"
    )
    d.assign(split=np.where(d.index.isin(test), "test", "development")).to_csv(
        OUT / "analysis_rows.csv", index=False
    )
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"기본 처리 MAE  {result['basic_test_mae']:.6f} km/L")
    print(f"최종 모델 MAE  {result['test_mae']:.6f} km/L")
    print(f"오차 감소율  {result['improvement_pct']:.2f}%")
    print(f"오차 1km/L 이내 비율  {result['within_one_kml_pct']:.2f}%")
    print("결과 저장 위치", OUT)
    print(
        testout.groupby("hybrid").agg(건수=("abs_error", "size"), MAE=("abs_error", "mean"))
    )
