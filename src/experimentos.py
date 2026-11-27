"""Experimentos: previsao de diabetes no dataset Pima Indians.
Modelos: Regressao Logistica, Arvore de Decisao e Random Forest.
Uso: python src/experimentos.py
"""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, recall_score, precision_score,
                             f1_score, roc_auc_score, confusion_matrix)

SEED = 42
COLS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
        "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]

df = pd.read_csv("data/diabetes.csv", header=None, names=COLS)

# Zeros biologicamente impossiveis viram valores ausentes
zero_invalid = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
missing = {c: int((df[c] == 0).sum()) for c in zero_invalid}
df[zero_invalid] = df[zero_invalid].replace(0, np.nan)

X, y = df.drop(columns="Outcome"), df["Outcome"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

models = {
    "Regressao Logistica": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Arvore de Decisao": DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=6,
                                            class_weight="balanced", random_state=SEED),
}

out = {"n": len(df), "positivos": int(y.sum()), "missing": missing, "modelos": {}}
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
for name, clf in models.items():
    pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("sc", StandardScaler()), ("clf", clf)])
    cvr = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=["roc_auc", "recall"])
    pipe.fit(X_tr, y_tr)
    p = pipe.predict(X_te); pr = pipe.predict_proba(X_te)[:, 1]
    r = {"cv_auc": float(cvr["test_roc_auc"].mean()), "cv_auc_std": float(cvr["test_roc_auc"].std()),
         "acc": accuracy_score(y_te, p), "prec": precision_score(y_te, p),
         "rec": recall_score(y_te, p), "f1": f1_score(y_te, p), "auc": roc_auc_score(y_te, pr),
         "cm": confusion_matrix(y_te, p).tolist()}
    if name == "Random Forest":
        imp = pipe.named_steps["clf"].feature_importances_
        r["importancias"] = dict(sorted(zip(X.columns, map(float, imp)), key=lambda t: -t[1]))
    if name == "Regressao Logistica":
        r["coef"] = dict(zip(X.columns, map(float, pipe.named_steps["clf"].coef_[0])))
    out["modelos"][name] = r
    print(f"{name:20s} AUC={r['auc']:.3f} Acc={r['acc']:.3f} Rec={r['rec']:.3f} F1={r['f1']:.3f} CV-AUC={r['cv_auc']:.3f}")

json.dump(out, open("results/resultados.json", "w"), indent=2, ensure_ascii=False)
print(json.dumps(out["missing"]), json.dumps(out["modelos"]["Random Forest"]["importancias"]))
