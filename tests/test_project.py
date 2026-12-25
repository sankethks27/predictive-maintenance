"""Verify source, causal windows, temporal labels, saved metrics and genuine notebook outputs."""
import base64,json,unittest
from zipfile import ZipFile
import numpy as np,pandas as pd
from src.prepare import ROOT,DATA,PROCESSED,REPORTS,MODELS,SOURCE,SOURCE_SHA,CSV_SHA,FEATURES,SENSORS,TARGET,raw_data,sha,config,load_events,aggregate,create_features,form_labels
from src.model import metrics,threshold_search,episodes,event_eval
from src.forecast import dataset,FTARGET,metrics as forecast_metrics
from src.predict import load_saved,replay_classification,replay_forecast
def report(n,**kw):return pd.read_csv(REPORTS/n,**kw)
class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=raw_data()
        cls.a=pd.read_csv(PROCESSED/'sensor_15min_aggregates.csv.gz',parse_dates=['window_end'],float_precision='round_trip').set_index('window_end')
        cls.known=pd.read_csv(PROCESSED/'maintenance_modeling.csv.gz',parse_dates=['window_end'],float_precision='round_trip')
        cls.audit=pd.read_csv(PROCESSED/'window_audit.csv',parse_dates=['window_end'])
        cls.forecast=pd.read_csv(PROCESSED/'oil_temperature_forecasting.csv.gz',parse_dates=['window_end'],float_precision='round_trip')
        cls.cfg=config();cls.events=load_events()
    def test_01_source_archive(self):
        self.assertEqual(sha(SOURCE),SOURCE_SHA);self.assertEqual(self.raw.shape,(1516948,17))
        self.assertEqual(self.raw.isna().sum().sum(),0);self.assertTrue(self.raw.timestamp.is_unique)
        self.assertEqual(len(SENSORS),15);self.assertTrue(self.raw.timestamp.is_monotonic_increasing)
        self.assertEqual(self.raw.timestamp.diff().dt.total_seconds().median(),10)
        self.assertEqual(self.raw['Unnamed: 0'].diff().dropna().unique().tolist(),[10.])
        with ZipFile(SOURCE) as z:self.assertIsNone(z.testzip())
    def test_02_complete_aggregate_grid(self):
        a=self.a;self.assertEqual(len(a),20464);self.assertEqual(a.readings.sum(),1516948)
        self.assertEqual(int(a.readings.eq(0).sum()),3374);self.assertEqual(int(a.valid_bin.sum()),16842)
        self.assertTrue((a.index.to_series().diff().dropna()==pd.Timedelta(minutes=15)).all())
        self.assertTrue(a.loc[a.readings.eq(0),'TP3__mean15'].isna().all())
        self.assertTrue(a.valid_bin.eq(a.readings.ge(45)).all())
        recomputed=aggregate(self.raw,self.cfg)
        pd.testing.assert_frame_equal(a,recomputed,check_exact=False,rtol=1e-11,atol=1e-12,check_freq=False)
    def test_03_causal_features_and_gap_rule(self):
        f=create_features(self.a,self.cfg)
        t=pd.Timestamp('2020-02-01 12:00')
        altered=self.a.copy();altered.loc[altered.index>t,'Oil_temperature__mean15']+=999
        f2=create_features(altered,self.cfg)
        pd.testing.assert_frame_equal(f.loc[:t],f2.loc[:t])
        k=self.known.set_index('window_end')
        np.testing.assert_allclose(k[FEATURES],f.loc[k.index,FEATURES],rtol=1e-10,atol=1e-11)
        valid=self.a.valid_bin.rolling(16,min_periods=16).sum()
        self.assertTrue(valid.loc[k.index].eq(16).all())
        self.assertEqual(len(FEATURES),88)
    def test_04_endpoint_boundaries(self):
        e=self.events.iloc[0];t=e.start_time
        idx=pd.DatetimeIndex([t-pd.Timedelta(hours=24,minutes=15),t-pd.Timedelta(hours=24),t-pd.Timedelta(minutes=15),t,e.end_time,e.end_time+pd.Timedelta(hours=1)])
        d=form_labels(idx,self.events,self.cfg,self.raw.timestamp.max())
        self.assertEqual(d[TARGET].iloc[:3].tolist(),[0,1,1]);self.assertEqual(d.label_status.iloc[3],'active_report');self.assertEqual(d.label_status.iloc[4],'active_report');self.assertEqual(d.label_status.iloc[5],'post_report_excluded')
        b=pd.Timestamp(self.cfg['validation_end'])
        d=form_labels(pd.DatetimeIndex([b-pd.Timedelta(hours=24,minutes=15),b-pd.Timedelta(hours=24)]),self.events,self.cfg,self.raw.timestamp.max())
        self.assertEqual(d.label_status.tolist(),['candidate','horizon_embargo'])
    def test_05_chronological_label_and_coverage(self):
        d=self.known;self.assertEqual(d.groupby('split').size().to_dict(),{'test':4071,'train':7869,'validation':1881});self.assertEqual(d.groupby('split')[TARGET].sum().to_dict(),{'test':52,'train':128,'validation':96})
        self.assertTrue(d.window_end.is_unique);self.assertEqual(d[TARGET].sum(),276)
        l=form_labels(pd.DatetimeIndex(d.window_end),self.events,self.cfg,self.raw.timestamp.max())
        np.testing.assert_array_equal(d[TARGET],l[TARGET]);self.assertTrue(l.label_status.eq('candidate').all());np.testing.assert_array_equal(d.split,l.split)
        self.assertEqual(d[d[TARGET].eq(1)].groupby('event_id').size().to_dict(),{'E1':64,'E2':64,'E3':96,'E4':52})
        self.assertEqual(len(self.audit),20464);self.assertEqual(int(self.audit.eligible.sum()),13821);self.assertTrue(self.audit.loc[~self.audit.eligible,TARGET].isna().all())
    def test_06_model_schema_and_validation_choice(self):
        m,meta=load_saved();b,_=load_saved('baseline')
        self.assertEqual(list(m.feature_names_in_),FEATURES);self.assertEqual(list(b.feature_names_in_),FEATURES)
        self.assertTrue(set(FEATURES).isdisjoint({'window_end','split','event_id',TARGET,FTARGET}))
        d=report('validation_model_comparison.csv');self.assertEqual(len(d),7);self.assertEqual(d.selected.sum(),1)
        chosen=d[d.selected].iloc[0];self.assertEqual(chosen.model,meta['selected_model'])
        self.assertAlmostEqual(chosen.average_precision,d[~d.model.str.contains('baseline')].average_precision.max(),places=12)
    def test_07_frozen_cutoff(self):
        v=self.known[self.known.split.eq('validation')];m,meta=load_saved()
        s=m.predict_proba(v[FEATURES])[:,1];cut,sw=threshold_search(v[TARGET],s)
        self.assertAlmostEqual(cut,meta['cutoff'],places=12)
        self.assertAlmostEqual(sw.loc[sw.chosen,'f2'].iloc[0],sw.f2.max());self.assertEqual(sw.chosen.sum(),1)
    def test_08_classification_replay_and_metrics(self):
        self.assertEqual(replay_classification(),4071)
        t=self.known[self.known.split.eq('test')];m,meta=load_saved();b,_=load_saved('baseline');r=report('test_metrics.csv')
        for i,(model,c) in enumerate([(m,meta['cutoff']),(m,.5),(b,.5)]):
            actual=metrics(t[TARGET],model.predict_proba(t[FEATURES])[:,1],c)
            for key in ['accuracy','precision','recall','f1','f2','average_precision','roc_auc','tn','fp','fn','tp']:self.assertAlmostEqual(r.iloc[i][key],actual[key],places=11)
        self.assertEqual(tuple(r.iloc[0][['tn','fp','fn','tp']]),(1724,2295,52,0))
    def test_09_episode_and_event_reconciliation(self):
        p=report('test_predictions.csv',parse_dates=['window_end']);t=self.known[self.known.split.eq('test')]
        e=episodes(p.window_end,p.selected_cutoff_alert,p.actual,p.event_id,'selected_validation_cutoff','test')
        self.assertEqual(len(e),312);self.assertEqual(e.alert_windows.sum(),2295);self.assertTrue(e.episode_type.eq('no listed event in horizon').all())
        ev=event_eval(t,p.selected_cutoff_alert,'selected_validation_cutoff','test')
        self.assertEqual(len(ev),1);self.assertEqual(ev.event_id.iloc[0],'E4');self.assertFalse(ev.detected_before_report.iloc[0])
        self.assertTrue(pd.isna(ev.earliest_lead_hours.iloc[0]));self.assertEqual(ev.eligible_pre_report_windows.iloc[0],52)
    def test_10_forecast_dataset_exact(self):
        d=dataset(self.a,self.cfg)
        self.assertEqual(d.groupby('split').size().to_dict(),{'test':4085,'train':7870,'validation':2065})
        np.testing.assert_array_equal(d.window_end,self.forecast.window_end)
        np.testing.assert_allclose(d[FEATURES+[FTARGET]],self.forecast[FEATURES+[FTARGET]],rtol=1e-10,atol=1e-11)
        t=d.iloc[0].window_end;future=self.a.loc[t+pd.Timedelta(minutes=15):t+pd.Timedelta(hours=1),'Oil_temperature__mean15']
        self.assertEqual(len(future),4);self.assertAlmostEqual(d.iloc[0][FTARGET],future.mean())
        for sp,boundary in [('train',self.cfg['train_end']),('validation',self.cfg['validation_end'])]:
            self.assertLess(d.loc[d.split.eq(sp),'window_end'].max()+pd.Timedelta(hours=1),pd.Timestamp(boundary))
    def test_11_forecast_replay_and_metrics(self):
        self.assertEqual(replay_forecast(),4085)
        t=self.forecast[self.forecast.split.eq('test')];m,meta=load_saved('forecast')
        self.assertEqual(list(m.feature_names_in_),FEATURES)
        r=report('forecast_test_metrics.csv');v=report('forecast_validation_comparison.csv')
        self.assertEqual(v.best_ml_candidate.sum(),1);self.assertEqual(v.loc[v.best_ml_candidate,'model'].iloc[0],meta['best_ml_model'])
        for i,p in enumerate([m.predict(t[FEATURES]),t.Oil_temperature__mean1h]):
            act=forecast_metrics(t[FTARGET],p)
            for key in ['mae_c','rmse_c','r2','mean_error_c']:self.assertAlmostEqual(r.iloc[i][key],act[key],places=11)
        self.assertLess(r.iloc[1].mae_c,r.iloc[0].mae_c)
    def test_12_provenance_and_license(self):
        self.assertEqual(len(self.events),4);self.assertTrue((self.events.end_time>=self.events.start_time).all())
        self.assertIn('CC BY 4.0',(DATA/'ATTRIBUTION.md').read_text())
        self.assertIn('10.24432/C5VW3R',(DATA/'source_manifest.json').read_text())
    def test_13_notebook_reconciliation(self):
        n=json.loads((ROOT/'notebooks/Predictive_Maintenance.ipynb').read_text());cells=[c for c in n['cells'] if c['cell_type']=='code']
        self.assertEqual(len(cells),11);self.assertEqual([c['execution_count'] for c in cells],list(range(1,12)))
        outs=[o for c in cells for o in c['outputs']];self.assertFalse(any(o['output_type']=='error' for o in outs))
        self.assertTrue(any('Notebook reconciliation checks: PASS' in ''.join(o.get('text',[])) for o in outs))
        imgs=[base64.b64decode(''.join(o['data']['image/png'])) for o in outs if 'image/png' in o.get('data',{})];figs=[p.read_bytes() for p in (REPORTS/'figures').glob('*.png')]
        self.assertEqual(len(imgs),15);self.assertEqual(set(imgs),set(figs));self.assertGreater((REPORTS/'Predictive_Maintenance.html').stat().st_size,500000)
if __name__=='__main__':unittest.main()
