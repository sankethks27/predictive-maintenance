"""Chronological baseline, supervised and anomaly models; validation-only selection."""
import json,time
import numpy as np,pandas as pd,joblib,sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score,roc_auc_score,precision_recall_curve,roc_curve,confusion_matrix,log_loss,brier_score_loss
from .prepare import ROOT,DATA,PROCESSED,REPORTS,MODELS,FEATURES,TARGET,prepare,save,sha,config,dump,load_events
from .estimators import NormalIsolationForest
BASE='Prior / no-warning baseline'
def candidates(seed):
    linear=lambda w:Pipeline([('scale',StandardScaler()),('classifier',LogisticRegression(C=.1,max_iter=1500,class_weight=w,random_state=seed))])
    return [
        (BASE,DummyClassifier(strategy='prior'),'Training class prior'),
        ('Logistic regression',linear(None),'Unweighted'),
        ('Balanced logistic regression',linear('balanced'),'Class weights'),
        ('Balanced random forest',RandomForestClassifier(n_estimators=160,max_depth=8,min_samples_leaf=8,class_weight='balanced_subsample',random_state=seed,n_jobs=1),'Class weights'),
        ('Balanced extra trees',ExtraTreesClassifier(n_estimators=160,max_depth=9,min_samples_leaf=6,class_weight='balanced',random_state=seed,n_jobs=1),'Class weights'),
        ('Balanced histogram gradient boosting',HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=12,min_samples_leaf=25,learning_rate=.08,class_weight='balanced',early_stopping=False,random_state=seed),'Class weights'),
        ('Isolation forest (normal reference)',NormalIsolationForest(seed),'Unsupervised fit to no-report training windows')
    ]
def metrics(y,s,t=.5):
    y=np.asarray(y,int);s=np.asarray(s,float);pred=s>=t
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    safe=lambda a,b:float(a/b) if b else 0.
    p=safe(tp,tp+fp);r=safe(tp,tp+fn);spec=safe(tn,tn+fp)
    return {'windows':len(y),'positive_windows':int(y.sum()),'prevalence':float(y.mean()),'threshold':float(t),'accuracy':safe(tp+tn,len(y)),'balanced_accuracy':(r+spec)/2,'precision':p,'recall':r,'specificity':spec,'f1':safe(2*p*r,p+r),'f2':safe(5*p*r,4*p+r),'average_precision':average_precision_score(y,s),'roc_auc':roc_auc_score(y,s),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'alert_windows':int(pred.sum()),'alert_rate':float(pred.mean()),'false_alert_windows_per_eligible_negative_day':safe(fp,tn+fp)*96,'score_brier_like_diagnostic':brier_score_loss(y,s)}
def threshold_search(y,s):
    y=np.asarray(y,int);s=np.asarray(s,float)
    p,r,t=precision_recall_curve(y,s);p=p[:-1];r=r[:-1]
    t=np.r_[t,np.nextafter(1.,np.inf)];p=np.r_[p,0.];r=np.r_[r,0.]
    f2=np.divide(5*p*r,4*p+r,out=np.zeros_like(p),where=4*p+r>0)
    f1=np.divide(2*p*r,p+r,out=np.zeros_like(p),where=p+r>0)
    alerts=len(y)-np.searchsorted(np.sort(s),t,'left');tp=np.rint(r*y.sum()).astype(int)
    d=pd.DataFrame({'threshold':t,'precision':p,'recall':r,'f1':f1,'f2':f2,'alert_windows':alerts,'tp':tp,'fp':alerts-tp})
    best=d.sort_values(['f2','threshold'],ascending=False).iloc[0];d['chosen']=d.threshold.eq(best.threshold)
    return float(best.threshold),d
def curves(y,s,label):
    p,r,t=precision_recall_curve(y,s);f,rec,t2=roc_curve(y,s)
    return pd.DataFrame({'model':label,'recall':r,'precision':p,'threshold':np.r_[t,np.nan]}),pd.DataFrame({'model':label,'fpr':f,'tpr':rec,'threshold':t2})
def episodes(t,pred,y,eids,label,split):
    """An episode is a contiguous run of flagged, eligible 15-minute decision windows."""
    t=pd.DatetimeIndex(t);pred=np.asarray(pred,bool);y=np.asarray(y,int);eids=np.asarray(eids)
    r=[];indices=np.flatnonzero(pred)
    if not len(indices):return pd.DataFrame(columns=['evaluation','split','episode_id','start_window_end','last_window_end','alert_windows','positive_windows','negative_windows','event_ids','episode_type'])
    cut=np.flatnonzero(np.diff(t[indices].asi8)!=pd.Timedelta(minutes=15).value)+1
    for i,ix in enumerate(np.split(indices,cut),1):
        n=int(y[ix].sum());ids=sorted(set(eids[ix][y[ix]==1].astype(str))-{'','nan'})
        r.append({'evaluation':label,'split':split,'episode_id':i,'start_window_end':t[ix[0]],'last_window_end':t[ix[-1]],'alert_windows':len(ix),'positive_windows':n,'negative_windows':len(ix)-n,'event_ids':';'.join(ids),'episode_type':'overlaps pre-report' if n else 'no listed event in horizon'})
    return pd.DataFrame(r)
def event_eval(d,pred,label,split):
    ev=load_events();pred=np.asarray(pred,bool);rows=[]
    for e in ev.itertuples():
        k=d.event_id.eq(e.event_id)&d[TARGET].eq(1)
        if not k.any():continue
        alerts=d.loc[k&pred,'window_end'];lead=(e.start_time-alerts.min()).total_seconds()/3600 if len(alerts) else np.nan
        late=(e.start_time-alerts.max()).total_seconds()/3600 if len(alerts) else np.nan
        rows.append({'evaluation':label,'split':split,'event_id':e.event_id,'reported_start':e.start_time,'eligible_pre_report_windows':int(k.sum()),'flagged_pre_report_windows':int(len(alerts)),'detected_before_report':bool(len(alerts)),'first_alert_window_end':alerts.min() if len(alerts) else pd.NaT,'earliest_lead_hours':lead,'latest_lead_hours':late})
    return pd.DataFrame(rows)
def workload(d,s,t,label,split):
    p=s>=t
    ep=episodes(d.window_end,p,d[TARGET],d.event_id,label,split);ev=event_eval(d,p,label,split)
    count_false=int(ep.episode_type.eq('no listed event in horizon').sum()) if len(ep) else 0
    return ep,ev,{'evaluation':label,'split':split,'eligible_windows':len(d),'eligible_observation_days':len(d)/96,'alert_windows':int(p.sum()),'alert_episodes':len(ep),'no_event_episodes':count_false,'events_with_eligible_windows':len(ev),'events_detected':int(ev.detected_before_report.sum()) if len(ev) else 0,'no_event_episodes_per_eligible_day':count_false/(len(d)/96)}
def train(known=None):
    if known is None:_,known,_=prepare()
    cfg=config();tr=known[known.split.eq('train')].copy();v=known[known.split.eq('validation')].copy();te=known[known.split.eq('test')].copy()
    models={};scores={};rows=[];vp=[]
    for label,m,method in candidates(cfg['seed']):
        start=time.monotonic();m.fit(tr[FEATURES],tr[TARGET]);s=m.predict_proba(v[FEATURES])[:,1]
        models[label]=m;scores[label]=s
        rows.append({'model':label,'training_method':method,'training_windows':int(tr[TARGET].eq(0).sum()) if label.startswith('Isolation') else len(tr),'training_seconds':time.monotonic()-start,**metrics(v[TARGET],s)})
        vp.append(pd.DataFrame({'model':label,'window_end':v.window_end.to_numpy(),'actual':v[TARGET].to_numpy(),'score':s}))
        print(label,'validation AP',round(rows[-1]['average_precision'],6),flush=True)
    board=pd.DataFrame(rows).sort_values(['average_precision','model'],ascending=[False,True]).reset_index(drop=True);winner=board[board.model.ne(BASE)].iloc[0].model
    board['selected']=board.model.eq(winner);save(board,'validation_model_comparison.csv')
    pd.concat(vp,ignore_index=True).to_csv(REPORTS/'validation_scores.csv.gz',index=False,compression={'method':'gzip','mtime':0},float_format='%.17g')
    model=models[winner];baseline=models[BASE];vs=scores[winner];cut,sweep=threshold_search(v[TARGET],vs)
    save(sweep,'validation_threshold_sweep.csv')
    save(pd.DataFrame([{'evaluation':'validation_selected_cutoff',**metrics(v[TARGET],vs,cut)},{'evaluation':'validation_default_cutoff',**metrics(v[TARGET],vs,.5)}]),'validation_cutoff_metrics.csv')
    # Test unopened for model/threshold selection.
    s=model.predict_proba(te[FEATURES])[:,1];b=baseline.predict_proba(te[FEATURES])[:,1]
    evaluations=[('selected_validation_cutoff',winner,s,cut),('selected_default_cutoff',winner,s,.5),('majority_baseline',BASE,b,.5)]
    tm=save(pd.DataFrame([{'evaluation':name,'model':label,**metrics(te[TARGET],score,thr)} for name,label,score,thr in evaluations]),'test_metrics.csv')
    pred=pd.DataFrame({'window_end':te.window_end.to_numpy(),'event_id':te.event_id.to_numpy(),'actual':te[TARGET].to_numpy(),'score':s,'selected_cutoff_alert':(s>=cut).astype(int),'default_cutoff_alert':(s>=.5).astype(int),'prior_score':b})
    pred.to_csv(REPORTS/'test_predictions.csv',index=False,float_format='%.17g')
    prs=[];rocs=[]
    for label,score in [(winner,s),(BASE,b)]:
        pr,roc=curves(te[TARGET],score,label);prs.append(pr);rocs.append(roc)
    save(pd.concat(prs,ignore_index=True),'test_pr_curve.csv');save(pd.concat(rocs,ignore_index=True),'test_roc_curve.csv')
    epa=[];eva=[];w=[]
    cases=[(v,vs,cut,'selected_validation_cutoff','validation')]+[(te,score,thr,name,'test') for name,_,score,thr in evaluations]
    for d,score,thr,name,split in cases:
        ep,ev,wl=workload(d,score,thr,name,split);epa.append(ep);eva.append(ev);w.append(wl)
    save(pd.concat(epa,ignore_index=True),'alert_episodes.csv');save(pd.concat(eva,ignore_index=True),'event_evaluation.csv');save(pd.DataFrame(w),'alert_workload.csv')
    daily=pred.assign(date=pred.window_end.dt.normalize()).groupby('date').agg(eligible_windows=('actual','size'),positive_windows=('actual','sum'),alerts=('selected_cutoff_alert','sum'),mean_score=('score','mean'),max_score=('score','max')).reset_index();save(daily,'test_daily_workload.csv')
    # Externally meaningful calibration is deliberately not claimed. Brier-like diagnostic can still compare bounded scores.
    bins=pd.cut(pred.score,np.linspace(0,1,11),include_lowest=True)
    cal=pred.assign(score_bin=bins).groupby('score_bin',observed=True).agg(windows=('actual','size'),positive_windows=('actual','sum'),mean_score=('score','mean'),observed_share=('actual','mean')).reset_index()
    cal.score_bin=cal.score_bin.astype(str);save(cal,'test_score_bins.csv')
    mp=MODELS/'selected_maintenance_model.joblib';bp=MODELS/'prior_baseline.joblib';joblib.dump(model,mp,compress=3);joblib.dump(baseline,bp,compress=3)
    meta={'selected_model':winner,'validation_ap':float(board.loc[board.selected,'average_precision'].iloc[0]),'cutoff':cut,'default_cutoff':.5,'features':FEATURES,'target':TARGET,'model_file':mp.name,'model_sha256':sha(mp),'baseline_file':bp.name,'baseline_sha256':sha(bp),'sklearn_version':sklearn.__version__,'numpy_version':np.__version__,'selection':'Highest validation AP among predefined non-baseline models; maximum validation F2 threshold (highest threshold breaks ties). No refit after validation.','usage':cfg['usage']}
    dump(MODELS/'model_metadata.json',meta)
    summary={'selected_model':winner,'cutoff':cut,'validation_models':board.to_dict('records'),'test_metrics':tm.to_dict('records'),'workload':w,'config':cfg,'limitations':'One asset; four reported episodes (two training, one validation, one test). Correlated rolling windows; no iid confidence bounds or generalizable event detection rate. Scores not validated probabilities or safety alerts.'}
    dump(REPORTS/'model_summary.json',summary)
    print(tm[['evaluation','model','average_precision','roc_auc','precision','recall','f1','tn','fp','fn','tp']].to_string(index=False),flush=True)
    print(pd.DataFrame(w).to_string(index=False),flush=True)
    return summary
if __name__=='__main__':train()
