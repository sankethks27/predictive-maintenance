"""Exploratory auxiliary task: average oil-temperature forecast over the NEXT 60 minutes.

Independent regression endpoint; not a proxy label for failure or RUL.
"""
import json
import numpy as np,pandas as pd,joblib,sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor,RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from .prepare import ROOT,PROCESSED,REPORTS,MODELS,FEATURES,create_features,config,save,dump,sha
FTARGET='future_1h_oil_temperature_c';PERSIST='Trailing one-hour mean (persistence)'
def dataset(a,cfg):
    z=a['Oil_temperature__mean15'].where(a.valid_bin)
    # At decision t, future bins end t+15, +30, +45 and +60 minutes.
    # Only the target uses future bins; all inputs were completed by t.
    y=z.rolling(4,min_periods=4).mean().shift(-4)
    x=create_features(a,cfg);x[FTARGET]=y
    t=x.index;end1=pd.Timestamp(cfg['train_end']);end2=pd.Timestamp(cfg['validation_end'])
    x['split']=np.where(t<end1,'train',np.where(t<end2,'validation','test'))
    horizon=t+pd.Timedelta(hours=1)
    # Any train/validation label at or beyond next boundary is purged; no target across split.
    forbidden=((t<end1)&(horizon>=end1))|((t>=end1)&(t<end2)&(horizon>=end2))
    x=x.loc[~forbidden].dropna();x.index.name='window_end'
    return x.reset_index()[['window_end','split']+FEATURES+[FTARGET]]
def metrics(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float)
    return {'windows':len(y),'mae_c':mean_absolute_error(y,p),'rmse_c':mean_squared_error(y,p)**.5,'r2':r2_score(y,p),'mean_error_c':float(np.mean(p-y))}
def run(a=None):
    cfg=config()
    if a is None:a=pd.read_csv(PROCESSED/'sensor_15min_aggregates.csv.gz',parse_dates=['window_end'],float_precision='round_trip').set_index('window_end')
    ds=dataset(a,cfg);ds.to_csv(PROCESSED/'oil_temperature_forecasting.csv.gz',index=False,compression={'method':'gzip','mtime':0},float_format='%.17g')
    tr=ds[ds.split.eq('train')];v=ds[ds.split.eq('validation')];te=ds[ds.split.eq('test')]
    save(ds.groupby('split',sort=False).agg(windows=(FTARGET,'size'),mean_target_c=(FTARGET,'mean'),first_window=('window_end','min'),last_window=('window_end','max')).reset_index(),'forecast_split_summary.csv')
    models={
        'Ridge regression':Pipeline([('scale',StandardScaler()),('regressor',Ridge(alpha=10))]),
        'Random forest regressor':RandomForestRegressor(n_estimators=80,max_depth=10,min_samples_leaf=8,random_state=cfg['seed'],n_jobs=1),
        'Histogram gradient boosting regressor':HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=30,learning_rate=.08,early_stopping=False,random_state=cfg['seed'])
    }
    rows=[{'model':PERSIST,**metrics(v[FTARGET],v['Oil_temperature__mean1h'])}]
    for label,m in models.items():
        m.fit(tr[FEATURES],tr[FTARGET]);vp=m.predict(v[FEATURES]);rows.append({'model':label,**metrics(v[FTARGET],vp)})
        print('Forecast',label,'validation MAE',round(rows[-1]['mae_c'],5),flush=True)
    board=pd.DataFrame(rows).sort_values(['mae_c','model']).reset_index(drop=True)
    best_ml=board[board.model.ne(PERSIST)].iloc[0].model;winner=board.iloc[0].model
    board['best_ml_candidate']=board.model.eq(best_ml);board['best_overall']=board.model.eq(winner);save(board,'forecast_validation_comparison.csv')
    # Report the best ML model and persistence baseline even if persistence wins.
    fitted=models[best_ml];p=fitted.predict(te[FEATURES]);b=te['Oil_temperature__mean1h'].to_numpy()
    tm=save(pd.DataFrame([{'model':best_ml,'evaluation':'best_ml_validation',**metrics(te[FTARGET],p)},{'model':PERSIST,'evaluation':'persistence',**metrics(te[FTARGET],b)}]),'forecast_test_metrics.csv')
    pd.DataFrame({'window_end':te.window_end.to_numpy(),'actual_future_mean_c':te[FTARGET].to_numpy(),'model_forecast_c':p,'persistence_forecast_c':b}).to_csv(REPORTS/'forecast_test_predictions.csv',index=False,float_format='%.17g')
    mp=MODELS/'selected_temperature_forecaster.joblib';joblib.dump(fitted,mp,compress=3)
    meta={'best_ml_model':best_ml,'best_overall_validation':winner,'model_file':mp.name,'model_sha256':sha(mp),'sklearn_version':sklearn.__version__,'features':FEATURES,'target':FTARGET,'selection':'Lowest validation MAE; persistence is compared explicitly. Exploratory secondary task, not failure/RUL prediction.','usage':cfg['usage']}
    dump(MODELS/'forecast_model_metadata.json',meta)
    print(tm.to_string(index=False),flush=True)
    return meta
if __name__=='__main__':run()
