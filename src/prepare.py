"""Validate source, construct trailing time-series features and pre-incident labels."""
from pathlib import Path
from zipfile import ZipFile
import hashlib,json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'data';PROCESSED=DATA/'processed';REPORTS=ROOT/'reports';MODELS=ROOT/'models'
SOURCE=DATA/'original/metropt3.zip';CSV_MEMBER='MetroPT3(AirCompressor).csv';PDF_MEMBER='Data Description_Metro.pdf'
SOURCE_SHA='aab991a970e58210de853bb8078ce0e63abb4d9412fdc5c79792dae3d8e1721a';CSV_SHA='db30ccb4ea402e3c8bf2c99db06e288d4f2a772f6928f9dbe26a920d69793e24';PDF_SHA='b00fac0e8899854078309bef4adaa480d82ecf14dc81c5097c3646973e824127'
ANALOG=['TP2','TP3','H1','DV_pressure','Reservoirs','Oil_temperature','Motor_current']
DIGITAL=['COMP','DV_eletric','Towers','MPG','LPS','Pressure_switch','Oil_level','Caudal_impulses']
SENSORS=ANALOG+DIGITAL;RAW_COLS=['Unnamed: 0','timestamp']+SENSORS;TARGET='incident_within_24h'
FEATURES=[f'{s}__{stat}' for s in ANALOG for stat in ['mean15','std15','min15','max15','mean1h','mean4h','std4h','delta1h']]+[f'{s}__{stat}' for s in DIGITAL for stat in ['mean15','mean1h','mean4h','delta1h']]
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def config():return json.loads((ROOT/'analysis_config.json').read_text())
def dump(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda x:x.item())+'\n',encoding='utf-8')
def save(d,n,where=REPORTS):d.to_csv(where/n,index=False,float_format='%.15g');return d
def raw_data():
    assert sha(SOURCE)==SOURCE_SHA
    with ZipFile(SOURCE) as z:
        assert set(z.namelist())=={CSV_MEMBER,PDF_MEMBER}
        for name,digest in [(CSV_MEMBER,CSV_SHA),(PDF_MEMBER,PDF_SHA)]:
            with z.open(name) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest
        with z.open(CSV_MEMBER) as f:d=pd.read_csv(f,parse_dates=['timestamp'],float_precision='round_trip')
    assert d.shape==(1516948,17) and list(d.columns)==RAW_COLS
    assert not d.isna().any().any() and d.timestamp.is_monotonic_increasing and d.timestamp.is_unique
    assert d['Unnamed: 0'].is_unique and d['Unnamed: 0'].is_monotonic_increasing
    assert np.isfinite(d[SENSORS].to_numpy()).all()
    for c in DIGITAL:assert set(d[c].unique())<={0.,1.}
    return d
def load_events():
    f=pd.read_csv(DATA/'failure_reports.csv',parse_dates=['start_time','end_time'])
    assert len(f)==4 and f.start_time.is_monotonic_increasing and (f.end_time>=f.start_time).all()
    return f
def aggregate(d,cfg):
    """A bin timestamp t contains observations on [t-15m, t), never after t."""
    x=d.set_index('timestamp')[SENSORS]
    rule=f"{cfg['bin_minutes']}min"
    g=x.resample(rule,label='right',closed='left')
    cnt=g.size();mean=g.mean();std=g[ANALOG].std(ddof=0);mn=g[ANALOG].min();mx=g[ANALOG].max()
    a=pd.DataFrame(index=cnt.index);a.index.name='window_end'
    a['readings']=cnt
    for c in SENSORS:a[c+'__mean15']=mean[c]
    for c in ANALOG:
        a[c+'__std15']=std[c];a[c+'__min15']=mn[c];a[c+'__max15']=mx[c]
    a['valid_bin']=cnt.ge(cfg['minimum_readings_per_bin'])
    return a
def create_features(a,cfg):
    """Four hours of consecutive valid bins, no interpolation/backfill across missing periods."""
    a=a.copy();out=pd.DataFrame(index=a.index)
    for c in SENSORS:
        z=a[c+'__mean15'].where(a.valid_bin)
        out[c+'__mean15']=z
        if c in ANALOG:
            for stat in ['std15','min15','max15']:out[c+'__'+stat]=a[c+'__'+stat].where(a.valid_bin)
        out[c+'__mean1h']=z.rolling(4,min_periods=4).mean()
        out[c+'__mean4h']=z.rolling(16,min_periods=16).mean()
        if c in ANALOG:out[c+'__std4h']=z.rolling(16,min_periods=16).std(ddof=0)
        out[c+'__delta1h']=z-z.shift(4)
    return out[FEATURES]
def form_labels(index,events,cfg,observation_end):
    """Positive ONSET in (t, t+24h]; excluded ongoing/recovery, tail and split-boundary label embargo."""
    t=pd.DatetimeIndex(index);h=pd.Timedelta(hours=cfg['prediction_horizon_hours'])
    ends=[pd.Timestamp(cfg['train_end']),pd.Timestamp(cfg['validation_end']),pd.Timestamp(observation_end)]
    split=np.where(t<ends[0],'train',np.where(t<ends[1],'validation','test'))
    label=np.zeros(len(t),dtype=int);event_id=np.full(len(t),'',object);active=np.zeros(len(t),bool);recovery=np.zeros(len(t),bool)
    for e in events.itertuples():
        pre=(t>=e.start_time-h)&(t<e.start_time)
        label[pre]=1;event_id[pre]=e.event_id
        active|=(t>=e.start_time)&(t<=e.end_time)
        recovery|=(t>e.end_time)&(t<=e.end_time+pd.Timedelta(hours=cfg['post_incident_exclusion_hours']))
    # Cut rows whose future label horizon crosses the split boundary or monitoring end.
    boundary=np.array([ends[{'train':0,'validation':1,'test':2}[s]] for s in split],dtype='datetime64[ns]')
    embargo=(t+h).to_numpy()>=boundary
    status=np.select([active,recovery,embargo],['active_report','post_report_excluded','horizon_embargo'],default='candidate')
    return pd.DataFrame({'split':split,'label_status':status,TARGET:label,'event_id':event_id},index=t)
def prepare():
    for p in [PROCESSED,REPORTS,MODELS]:p.mkdir(parents=True,exist_ok=True)
    cfg=config();assert (cfg['bin_minutes'],cfg['lookback_hours'],cfg['prediction_horizon_hours'])==(15,4,24)
    d=raw_data();events=load_events();a=aggregate(d,cfg);features=create_features(a,cfg)
    labels=form_labels(a.index,events,cfg,d.timestamp.max())
    frame=a[['readings','valid_bin']].join(labels).join(features)
    bad=features.isna().any(axis=1)|~np.isfinite(features.to_numpy()).all(axis=1)
    frame.loc[frame.label_status.eq('candidate')&bad,'label_status']='insufficient_history'
    frame['eligible']=frame.label_status.eq('candidate')
    frame.loc[frame.eligible,'label_status']='eligible'
    frame.loc[~frame.eligible,TARGET]=np.nan
    frame.index.name='window_end'
    # Full 15-minute aggregate table including gaps; processed modeling dataset only eligible rows.
    a.reset_index().to_csv(PROCESSED/'sensor_15min_aggregates.csv.gz',index=False,compression={'method':'gzip','mtime':0},float_format='%.17g')
    frame.reset_index()[['window_end','readings','valid_bin','split','label_status','eligible',TARGET,'event_id']].to_csv(PROCESSED/'window_audit.csv',index=False)
    known=frame[frame.eligible].copy();known[TARGET]=known[TARGET].astype(int)
    known.reset_index()[['window_end','split','event_id',TARGET]+FEATURES].to_csv(PROCESSED/'maintenance_modeling.csv.gz',index=False,compression={'method':'gzip','mtime':0},float_format='%.17g')
    split=known.groupby('split',sort=False).agg(windows=(TARGET,'size'),positive_windows=(TARGET,'sum'),first_window=(TARGET,lambda s:s.index.min()),last_window=(TARGET,lambda s:s.index.max())).reset_index()
    split['negative_windows']=split.windows-split.positive_windows;split['positive_rate']=split.positive_windows/split.windows
    split['reported_events']=split.split.map(known[known[TARGET].eq(1)].groupby('split').event_id.nunique()).fillna(0).astype(int);save(split,'split_summary.csv')
    coverage=frame.groupby(['split','label_status'],sort=False).size().rename('windows').reset_index();save(coverage,'window_eligibility.csv')
    delta=d.timestamp.diff().dt.total_seconds().dropna()
    cadence=delta.value_counts().rename_axis('seconds').rename('count').reset_index();save(cadence,'sampling_interval_counts.csv')
    daily=a.groupby(a.index.normalize()).agg(readings=('readings','sum'),valid_bins=('valid_bin','sum'));daily.index.name='date';daily.reset_index(inplace=True);save(daily,'daily_coverage.csv')
    month=d.groupby(d.timestamp.dt.to_period('M')).size().rename('readings').reset_index();month.timestamp=month.timestamp.astype(str);save(month,'monthly_readings.csv')
    event_rows=[]
    for e in events.itertuples():
        h=pd.Timedelta(hours=24);raw_pre=int(d.timestamp.between(e.start_time-h,e.start_time,inclusive='left').sum())
        active=int(d.timestamp.between(e.start_time,e.end_time).sum());positive=known[(known.event_id==e.event_id)&known[TARGET].eq(1)]
        event_rows.append({'event_id':e.event_id,'start_time':e.start_time,'end_time':e.end_time,'source_readings_pre24h':raw_pre,'source_readings_active':active,'eligible_pre24h_windows':len(positive),'eligible_coverage_fraction':len(positive)/96,'split':positive.split.iloc[0] if len(positive) else 'none'})
    save(pd.DataFrame(event_rows),'incident_coverage.csv')
    tr=known[known.split.eq('train')]
    summ=tr.groupby(TARGET)[FEATURES].agg(['mean','std','min','median','max']).T.reset_index();summ.columns=['feature','statistic','no_report_within_24h','report_within_24h'];save(summ,'training_feature_summary.csv')
    save(pd.DataFrame({'source_column':RAW_COLS,'dtype':d.dtypes.astype(str).values,'missing':d.isna().sum().values,'role':['row_index','timestamp']+['sensor']*15}),'column_audit.csv')
    q={'raw_rows':len(d),'raw_columns':len(d.columns),'sensors':len(SENSORS),'analog_sensors':len(ANALOG),'digital_sensors':len(DIGITAL),'missing_cells':int(d.isna().sum().sum()),'duplicate_timestamps':int(d.timestamp.duplicated().sum()),'source_index_step':int(d['Unnamed: 0'].diff().mode()[0]),'source_index_unique':bool(d['Unnamed: 0'].is_unique),'first_timestamp':str(d.timestamp.min()),'last_timestamp':str(d.timestamp.max()),'median_sampling_seconds':float(delta.median()),'mode_sampling_seconds':float(delta.mode()[0]),'largest_gap_seconds':float(delta.max()),'gaps_over_60_seconds':int(delta.gt(60).sum()),'expected_15min_bins':len(a),'empty_bins':int(a.readings.eq(0).sum()),'valid_15min_bins':int(a.valid_bin.sum()),'eligible_windows':len(known),'positive_windows':int(known[TARGET].sum()),'negative_windows':int(known[TARGET].eq(0).sum()),'reported_incidents':len(events),'features':len(FEATURES),'source_sha256':SOURCE_SHA,'source_csv_sha256':CSV_SHA,'notes':'No inserted synthetic sensor rows. Unreported incidents may exist; negative means no listed report onset within horizon. One asset, four reported incidents. Active/recovery and boundary windows excluded.'}
    dump(REPORTS/'data_quality.json',q);print(json.dumps(q,indent=2),flush=True);return a,known.reset_index(),q
if __name__=='__main__':prepare()
