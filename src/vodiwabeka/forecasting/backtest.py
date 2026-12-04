# Ported unchanged from the research code of "Reading the Signals of Aeration"
# (pdm_aeration_wwtps/utils.py (backtest_classifier_proba), commit c84de0c).
import pandas as pd

def backtest_classifier_proba(forecaster, series, exog, cv):
    """Backtest a recursive multi-series classifier and return ON-probabilities.

    ``backtesting_forecaster_multiseries`` only returns hard labels for a
    classifier. This loop uses the same folds and refit schedule (from
    ``cv.split``) and, at each fold origin, builds the predictor matrix of the
    recursive multi-step forecast with ``create_predict_X`` — i.e. exactly the
    features ``predict`` would use, with the classifier's own predicted labels
    fed back as lags — and applies ``predict_proba`` to it. The probabilities
    therefore have the same forecast horizon as the regressor's backtest
    predictions, and ``proba >= 0.5`` reproduces ``predict``.

    Returns a DataFrame indexed by timestamp with columns ``level``, ``fold``
    and ``pred_on_prob`` (same layout as the backtesting output).
    """
    from copy import deepcopy

    forecaster = deepcopy(forecaster)
    folds = cv.split(X=series, as_pandas=True)
    out = []
    for _, fold in folds.iterrows():
        if fold['fit_forecaster']:
            forecaster.fit(
                series=series.iloc[fold['train_start']:fold['train_end']],
                exog=exog.iloc[fold['train_start']:fold['train_end']],
                suppress_warnings=True,
            )
        X = forecaster.create_predict_X(
            steps=fold['test_end'] - fold['test_start'],
            last_window=series.iloc[fold['last_window_start']:fold['last_window_end']],
            exog=exog.iloc[fold['test_start']:fold['test_end']],
            suppress_warnings=True,
        )
        out.append(pd.DataFrame(
            {
                'level': X['level'].to_numpy(),
                'fold': fold['fold'],
                'pred_on_prob': forecaster.estimator.predict_proba(X.drop(columns='level'))[:, 1],
            },
            index=X.index,
        ))
    return pd.concat(out)
