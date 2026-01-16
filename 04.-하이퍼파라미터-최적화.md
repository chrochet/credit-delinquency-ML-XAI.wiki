
## ✅ 04. Optuna 기반 하이퍼파라미터 최적화

### ✔️ 1. 튜닝 목적

* 기본 파라미터로도 모델 학습은 가능하지만,
* 성능을 더 끌어올리기 위해 **Optuna 기반 자동 하이퍼파라미터 탐색**을 수행

특히,

* 트리 기반 모델은 파라미터 조합에 따라

  * 과적합 여부
  * 학습 안정성
  * 소수 클래스(연체 위험) 탐지 능력(Recall)

이 크게 달라지므로 **튜닝이 필수적**임.

---

### ✔️ 2. 탐색 방식

* Optuna Trial 기반으로 모델별 탐색 공간(Search space)을 정의
* 목적함수(Objective)는 검증 데이터 기준 **F1-score 최대화**로 설정

---

### ✔️ 3. Optuna 튜닝 코드 (예시: LightGBM)

<details>
<summary>💻 code | Optuna + LightGBM 튜닝</summary>
<div markdown="1">

```python
import optuna
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold


def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1200),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 16, 128),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 5.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 5.0),
        "random_state": 42,
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    f1_scores = []
    for train_idx, valid_idx in skf.split(X_train_res, y_train_res):
        X_tr, X_val = X_train_res.iloc[train_idx], X_train_res.iloc[valid_idx]
        y_tr, y_val = y_train_res.iloc[train_idx], y_train_res.iloc[valid_idx]

        model = LGBMClassifier(**params)
        model.fit(X_tr, y_tr)
        preds = model.predict(X_val)

        f1_scores.append(f1_score(y_val, preds))

    return sum(f1_scores) / len(f1_scores)


study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=30)

print("Best F1:", study.best_value)
print("Best Params:", study.best_params)
```

</div>
</details>

---

### ✔️ 4. 최적 파라미터 적용

* Optuna가 탐색한 `best_params`를 기반으로
* 최종 LightGBM 모델을 재학습 후, 테스트셋 성능평가에 사용

<details>
<summary>💻 code | Best Params로 최종 모델 학습</summary>
<div markdown="1">

```python
best_params = study.best_params
best_params["random_state"] = 42

best_lgbm = LGBMClassifier(**best_params)
best_lgbm.fit(X_train_res, y_train_res)
```

</div>
</details>

---