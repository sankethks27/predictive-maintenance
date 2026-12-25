"""Offline saved score replay, no live equipment control or maintenance recommendation."""
import json
import numpy as np,pandas as pd,joblib,sklearn
from .prepare import MODELS,PROCESSED,REPORTS,FEATURES,TARGET,sha
def load_saved(kind='classification'):
    filename={'classification':'model_metadata.json','baseline':'model_metadata.json','forecast':'forecast_model_metadata.json'}[kind]
    m=json.loads((MODELS/filename).read_text())
    if sklearn.__version__!=m['sklearn_version']:raise ValueError('Use pinned scikit-learn version.')
    key='baseline' if kind=='baseline' else 'model';p=MODELS/m[key+'_file']
    if sha(p)!=m[key+'_sha256']:raise ValueError('Model integrity failure; never load untrusted joblib files.')
    return joblib.load(p),m
def replay_classification():
    d=pd.read_csv(PROCESSED/'maintenance_modeling.csv.gz',parse_dates=['window_end'],float_precision='round_trip')
    d=d[d.split.eq('test')];expected=pd.read_csv(REPORTS/'test_predictions.csv',parse_dates=['window_end'],float_precision='round_trip')
    m,meta=load_saved();base,_=load_saved('baseline')
    np.testing.assert_array_equal(d.window_end,expected.window_end);np.testing.assert_array_equal(d[TARGET],expected.actual)
    p=m.predict_proba(d[FEATURES])[:,1];b=base.predict_proba(d[FEATURES])[:,1]
    np.testing.assert_allclose(p,expected.score,rtol=1e-10,atol=1e-12);np.testing.assert_allclose(b,expected.prior_score,rtol=1e-10,atol=1e-12)
    np.testing.assert_array_equal(p>=meta['cutoff'],expected.selected_cutoff_alert)
    return len(d)
def replay_forecast():
    from .forecast import FTARGET
    d=pd.read_csv(PROCESSED/'oil_temperature_forecasting.csv.gz',parse_dates=['window_end'],float_precision='round_trip')
    d=d[d.split.eq('test')];p=pd.read_csv(REPORTS/'forecast_test_predictions.csv',parse_dates=['window_end'],float_precision='round_trip')
    m,_=load_saved('forecast')
    np.testing.assert_array_equal(d.window_end,p.window_end);np.testing.assert_allclose(d[FTARGET],p.actual_future_mean_c,rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(m.predict(d[FEATURES]),p.model_forecast_c,rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(d.Oil_temperature__mean1h,p.persistence_forecast_c,rtol=1e-10,atol=1e-12)
    return len(d)
if __name__=='__main__':print('Replayed classification windows:',replay_classification());print('Replayed forecasting windows:',replay_forecast())
