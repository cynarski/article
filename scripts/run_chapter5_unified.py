"""Chapter 5: one outcome (BTC decline >=10% within 60 calendar days).

Protocol C: fixed model configurations, common dates, purged expanding
walk-forward, identical validation-only alarm-budget rule. This is a NEW
experiment, not a reconstruction of archived protocols A/B.
Requires the genuine frozen prices, complete raw LPPLS windows and the
corrected sampled-BSADF reference (notebook 13). No synthetic fallback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             confusion_matrix, precision_score, recall_score,
                             f1_score)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from bubble_tools import future_drop_labels
from lppls_research.availability import TemporalAvailabilityValidator
from lppls_research.event_benchmarks import bsadf_asof_features, purged_year_split
from lppls_research.features import LPPLSAcceptanceCriteria, build_lppls_daily_features, LPPLS_METRICS
from lppls_research.quality import normalize_prices, verify_fits, sha256_file
from plot_oos_publication_figures import evaluate_event_metrics

YEARS = (2021, 2022, 2023, 2024)
BUDGETS = (.10, .20, .30)
FILTERS = (.80, .90, .95)
RULES = {"LPPLS-CI": "lppls_ci", "BSADF-gap": "bsadf_gap"}
ML = ("LogisticRegression", "DecisionTree", "XGBoost", "LightGBM", "CatBoost")
METHODS = (*RULES, *ML)
PRICE = ["ret_1d", *[f"momentum_{n}d" for n in (7,14,30,60)],
         *[f"volatility_{n}d" for n in (7,30,60)],
         *[f"drawdown_{n}d" for n in (30,90)]]
LPPLS = ["lppls_ci", "lppls_n_accepted", *LPPLS_METRICS]
PARAMS = {
    "LogisticRegression": dict(C=1., max_iter=2500, random_state=42),
    "DecisionTree": dict(max_depth=3, min_samples_leaf=30, random_state=42),
    "XGBoost": dict(n_estimators=180, max_depth=3, learning_rate=.06,
                    subsample=.8, colsample_bytree=.8, min_child_weight=3,
                    reg_lambda=5, tree_method="hist", n_jobs=2,
                    random_state=42, eval_metric="logloss"),
    "LightGBM": dict(n_estimators=180, learning_rate=.06, num_leaves=15,
                     min_child_samples=30, random_state=42, n_jobs=2, verbosity=-1),
    "CatBoost": dict(iterations=180, depth=3, learning_rate=.06, l2_leaf_reg=5,
                     random_seed=42, thread_count=2, verbose=False,
                     allow_writing_files=False),
}

def validate_inputs(prices_path, fits_path, reference_path):
    p = normalize_prices(pd.read_csv(prices_path), require_daily=True)
    expected = pd.date_range("2015-01-01", "2024-12-31", freq="D")
    if not pd.DatetimeIndex(p.date).equals(expected):
        raise ValueError("Expected complete BTC calendar 2015–2024 (3653 days)")
    fits = pd.read_csv(fits_path)
    stats = verify_fits(fits, expected_rows=107240)
    if stats["accepted_fits"] != 1518 or stats["unique_end_dates"] != 3624:
        raise ValueError(f"Raw fit audit differs from frozen archive: {stats}")
    ref = pd.read_csv(reference_path, parse_dates=["date","reference_available_at"])
    ref = ref.sort_values("date").reset_index(drop=True)
    if not pd.DatetimeIndex(ref.date).equals(expected):
        raise ValueError("Reference must cover the identical BTC calendar")
    if "price" not in ref or not np.allclose(p.price, ref.price, rtol=1e-10, atol=1e-8):
        raise ValueError("Reference prices differ from supplied frozen closes")
    bsadf_asof_features(ref)  # rejects future reference timestamps
    if ref.bubble_state_gsadf.count() != 3534 or ref.bubble_state_gsadf.sum() != 693:
        raise ValueError("Reference is not the corrected 199-repetition BSADF archive; rerun notebook 13")
    expected_windows = {(expected[s], expected[s+length-1])
                        for s in range(0,len(expected)-29,5)
                        for length in range(30,min(180,len(expected)-s)+1)}
    if set(zip(pd.to_datetime(fits.win_start),pd.to_datetime(fits.win_end))) != expected_windows:
        raise ValueError("Raw LPPLS window grid differs from expected archive")
    return p, fits, ref

def daily_data(prices, fits, reference, r2):
    d = future_drop_labels(prices, thresholds=(10,), horizons=(60,))
    log = np.log(d.price)
    d["ret_1d"] = log.diff()
    for n in (7,14,30,60):
        d[f"momentum_{n}d"] = log.diff(n)
    for n in (7,30,60):
        d[f"volatility_{n}d"] = d.ret_1d.rolling(n, min_periods=n).std()
    for n in (30,90):
        d[f"drawdown_{n}d"] = d.price / d.price.rolling(n, min_periods=n).max() - 1
    daily = build_lppls_daily_features(
        fits, calendar=d.date, criteria=LPPLSAcceptanceCriteria(r2_min=r2))
    if int(daily.lppls_n_all.sum()) != len(fits):
        raise ValueError("Fit aggregation lost windows")
    coverage = dict(r2_min=r2, accepted_windows=int(daily.lppls_n_accepted.sum()),
                    days_with_signal=int(daily.lppls_n_accepted.gt(0).sum()),
                    days_with_fits=int(daily.lppls_n_all.gt(0).sum()))
    d = d.merge(daily, on="date", validate="one_to_one").merge(
        bsadf_asof_features(reference), on="date", validate="one_to_one")
    d = d.rename(columns={"drop_10_h60":"target", "label_end_60":"label_end"})
    d = d.loc[d.target.notna() & d.bsadf_gap.notna()].copy()
    d["target"] = d.target.astype(int)
    return d, coverage

def choose_threshold(y, score, budget):
    """Max balanced accuracy subject to validation alarm share <= budget.

    Consider every distinct finite score and the always-off threshold.
    Ties: fewer alarm days, then larger threshold. Single-class validation
    has no meaningful balanced accuracy; explicitly return always-off.
    """
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    if len(y) != len(score) or not len(y) or not np.isfinite(score).all():
        raise ValueError("Invalid validation scores")
    if not set(y) <= {0, 1} or not 0 <= budget <= 1:
        raise ValueError("Invalid labels or budget")
    if np.unique(y).size < 2:
        return np.inf, "one_class_validation"
    order = np.argsort(-score, kind="stable")
    s, target = score[order], y[order]
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
    n_alarm = ends + 1
    tp = np.cumsum(target)[ends]
    fp = n_alarm - tp
    ba = .5 * (tp / y.sum() + 1 - fp / (len(y) - y.sum()))
    candidates = [(0.5, 0, np.inf)]
    candidates.extend((float(b), -int(n), float(t)) for b,n,t in
                      zip(ba,n_alarm,s[ends]) if n / len(y) <= budget)
    best = max(candidates)
    return best[2], "always_off_optimum" if np.isinf(best[2]) else "validated"

def score_model(name, train, val, test):
    if name in RULES:
        return tuple(part[RULES[name]].to_numpy(float) for part in (val,test))
    factories = {"LogisticRegression": LogisticRegression, "DecisionTree": DecisionTreeClassifier,
                 "XGBoost": XGBClassifier, "LightGBM": LGBMClassifier, "CatBoost": CatBoostClassifier}
    steps = [SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)]
    if name == "LogisticRegression":
        steps.append(StandardScaler())
    preprocess = make_pipeline(*steps)
    cols = PRICE + LPPLS
    X = preprocess.fit_transform(train[cols])
    model = factories[name](**PARAMS[name])
    model.fit(X, train.target)
    return tuple(model.predict_proba(preprocess.transform(part[cols]))[:,1] for part in (val,test))

def metrics(part):
    y, a, s = part.target.to_numpy(), part.alarm.to_numpy(), part.score.to_numpy()
    tn,fp,fn,tp = confusion_matrix(y,a,labels=[0,1]).ravel()
    return dict(n=len(y), n_positive=int(y.sum()), TN=int(tn), FP=int(fp),
                FN=int(fn), TP=int(tp), AP=average_precision_score(y,s) if y.sum() else np.nan,
                ROC_AUC=roc_auc_score(y,s) if np.unique(y).size==2 else np.nan,
                precision=precision_score(y,a,zero_division=0), recall=recall_score(y,a,zero_division=0),
                F1=f1_score(y,a,zero_division=0), specificity=tn/(tn+fp) if tn+fp else np.nan,
                time_in_alarm=float(a.mean()))

def run_folds(data, methods=METHODS):
    validation, forecasts = [], []
    for year in YEARS:
        tr, va, te = purged_year_split(data, year)
        TemporalAvailabilityValidator.check_split(tr,va,te,label_end_col="label_end")
        if tr.target.nunique() != 2:
            raise ValueError(f"Single class training: {year}")
        for method in methods:
            vs, ts = score_model(method,tr,va,te)
            if not np.isfinite(ts).all():
                raise ValueError(f"Nonfinite test scores: {method}, {year}")
            for budget in BUDGETS:
                threshold,status = choose_threshold(va.target,vs,budget)
                for part,scores,collector in ((va,vs,validation),(te,ts,forecasts)):
                    row = part[["date","target","label_end"]].copy()
                    row["year"],row["model"],row["budget"] = year,method,budget
                    row["feature_group"] = RULES[method] if method in RULES else "Price+LPPLS"
                    row["score"],row["threshold"],row["threshold_status"] = scores,threshold,status
                    row["alarm"] = (scores>=threshold).astype(int)
                    collector.append(row)
    v,p = pd.concat(validation,ignore_index=True),pd.concat(forecasts,ignore_index=True)
    expected = pd.date_range("2021-01-01","2024-11-01")
    labels = None
    for key,part in p.groupby(["model","budget"]):
        part = part.sort_values("date")
        if not pd.DatetimeIndex(part.date).equals(expected) or part.target.sum()!=764:
            raise ValueError(f"OOS calendar/positive count differs from frozen archive: {key}")
        if labels is None: labels = part.target.to_numpy()
        if not np.array_equal(labels,part.target.to_numpy()):
            raise ValueError(f"Different labels on common OOS dates: {key}")
    if v.groupby(["year","model","budget"]).alarm.mean().reset_index().eval("alarm > budget + 1e-12").any():
        raise AssertionError("Validation alarm budget violated")
    return v,p

def summarize(p, keys):
    return pd.DataFrame([dict(zip(keys,key if isinstance(key,tuple) else (key,)), **metrics(part))
                         for key,part in p.groupby(keys,sort=False)])

def events(p, reference):
    rows = []
    for budget,part in p.groupby("budget"):
        e = evaluate_event_metrics(part,reference,horizon=60)
        e["budget"] = budget
        rows.append(e)
    return pd.concat(rows,ignore_index=True)

def figures(summary, annual, event, sensitivity, out):
    chosen = summary[summary.budget.eq(.30)].set_index("model").reindex(METHODS)
    fig,ax = plt.subplots(figsize=(10,5),layout="constrained")
    chosen[["AP","ROC_AUC","precision","recall","F1","specificity"]].plot.bar(ax=ax)
    ax.axhline(764/1401,ls="--",color="black",lw=1,label="AP baseline")
    ax.set(ylabel="Metric",ylim=(0,1.05),title="Seven families: 30% validation alarm budget")
    ax.legend(ncol=3,fontsize=8)
    fig.savefig(out/"chapter5_seven_methods.png",dpi=220); plt.close(fig)
    fig,ax = plt.subplots(figsize=(9,4),layout="constrained")
    annual[annual.budget.eq(.30)].pivot(index="year",columns="model",values="AP").plot(marker="o",ax=ax)
    ax.set(ylabel="Average Precision",xlabel="OOS year",ylim=(0,1))
    ax.legend(fontsize=8,ncol=2)
    fig.savefig(out/"chapter5_yearly_ap.png",dpi=220); plt.close(fig)
    fig,ax = plt.subplots(figsize=(9,5),layout="constrained")
    for method,part in event.groupby("model"):
        part=part.sort_values("budget")
        ax.plot(100*part.time_in_alarm,100*part.event_recall,marker="o",label=method)
    ax.set(xlabel="Realized OOS time in alarm (%)",ylabel="Event recall (%)",
           title="Validation budgets: 10%, 20%, 30% (in that order)")
    ax.legend(fontsize=8,ncol=2); ax.grid(alpha=.2)
    fig.savefig(out/"chapter5_alarm_budgets.png",dpi=220); plt.close(fig)
    fig,ax = plt.subplots(figsize=(9,5),layout="constrained")
    for method,part in event[event.budget.eq(.30)].groupby("model"):
        ax.scatter(part.unconfirmed_onsets_per_year,part.median_lead_days,label=method)
    ax.set(xlabel="Unconfirmed new warnings per year",ylabel="Median lead (days)",
           title="Event comparison (30% validation budget; detected events only)")
    ax.legend(fontsize=8,ncol=2); ax.grid(alpha=.2)
    fig.savefig(out/"chapter5_event_comparison.png",dpi=220); plt.close(fig)
    fig,ax = plt.subplots(figsize=(8,4.5),layout="constrained")
    for method,part in sensitivity[sensitivity.budget.eq(.30)].groupby("model"):
        ax.plot(part.r2_min,part.AP,marker="o",label=method)
    ax.axhline(764/1401,ls="--",color="black",label="AP baseline")
    ax.set(xlabel="Minimum LPPLS R²",ylabel="Average Precision",xticks=FILTERS,ylim=(0,1),
           title="Same 10% / 60-day outcome: filter sensitivity")
    ax.legend(); fig.savefig(out/"chapter5_filter_ap.png",dpi=220); plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices",type=Path,required=True)
    parser.add_argument("--fits",type=Path,required=True)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--out",type=Path,default=ROOT/"21_wyniki_chapter5")
    args = parser.parse_args()
    prices,fits,ref = validate_inputs(args.prices,args.fits,args.reference)
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    d,c = daily_data(prices,fits,ref,.90)
    v,p = run_folds(d)
    summary = summarize(p,["model","budget"])
    annual = summarize(p,["model","budget","year"])
    e = events(p,ref)
    # Always-positive is a descriptive benchmark, not a budget-feasible method.
    base = p[(p.model=="LPPLS-CI") & p.budget.eq(.30)].copy()
    base["score"],base["alarm"] = 1.,1
    baseline = pd.DataFrame([metrics(base)])
    sens,cover = [],[]
    for r2 in FILTERS:
        if r2 == .90:
            q, cov = p[p.model.isin(["LPPLS-CI","XGBoost"])], c
        else:
            d2,cov = daily_data(prices,fits,ref,r2)
            _,q = run_folds(d2,methods=("LPPLS-CI","XGBoost"))
        z = summarize(q,["model","budget"]); z["r2_min"]=r2
        sens.append(z); cover.append(cov)
    sensitivity = pd.concat(sens,ignore_index=True)
    for name,frame in {"validation_scores":v,"OOS_predictions":p,"summary":summary,
                       "yearly_metrics":annual,"event_metrics":e,"always_positive":baseline,
                       "filter_sensitivity":sensitivity,"filter_coverage":pd.DataFrame(cover)}.items():
        frame.to_csv(out/f"{name}.csv",index=False)
    figures(summary,annual,e,sensitivity,out)
    meta = dict(protocol="C (new fixed configurations; not archived A/B)",drop_pct=10,horizon=60,
                years=YEARS,budgets=BUDGETS,filters=FILTERS,model_parameters=PARAMS,
                hashes={str(f):sha256_file(f) for f in (args.prices,args.fits,args.reference)},
                note="Exploratory historical OOS; not virgin holdout. BSADF is sampled approximation.")
    (out/"run_metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(summary.to_string(index=False))

if __name__ == "__main__":
    main()
