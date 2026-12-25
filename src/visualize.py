"""Charts from verified processed data and holdout report tables."""
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import PercentFormatter
from .prepare import PROCESSED,REPORTS,load_events
TEAL='#008982';NAVY='#17354A';BLUE='#4779A6';GRAY='#8999A7';ORANGE='#D56745';BG='#F2F6F8'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':13,'axes.titleweight':'bold','axes.labelcolor':NAVY,'text.color':NAVY,'axes.edgecolor':NAVY,'xtick.color':NAVY,'ytick.color':NAVY,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.17,'axes.axisbelow':True,'legend.frameon':False})
def read(n,**kw):return pd.read_csv(REPORTS/n,**kw)
def save(fig,name):fig.savefig(REPORTS/'figures'/name,dpi=150,bbox_inches='tight',facecolor=fig.get_facecolor());plt.close(fig)
def pct(a,axis='y'):getattr(a,f'{axis}axis').set_major_formatter(PercentFormatter(1))
def dates(ax):ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4,maxticks=9));ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
def confusion(a,r,title):
    mat=np.array([[r.tn,r.fp],[r.fn,r.tp]],int)
    a.imshow(np.log1p(mat),cmap='Blues',vmin=0,vmax=np.log1p(mat.max()))
    for i in range(2):
        for j in range(2):a.text(j,i,f'{mat[i,j]:,}',ha='center',va='center',weight='bold',fontsize=15,color='white' if np.log1p(mat[i,j])>.6*np.log1p(mat.max()) else NAVY)
    a.set(xticks=[0,1],yticks=[0,1],xticklabels=['No report','Upcoming'],yticklabels=['No report','Upcoming'],xlabel='Predicted window',ylabel='Observed label',title=title);a.grid(False)
def pr_ax(ax,pr,r,base):
    q=pr[pr.model.eq(r.model)].iloc[:-1]  # omit conventional (recall=0, precision=1) endpoint for zoom
    ax.step(q.recall,q.precision,where='post',color=TEAL,lw=2,label=f'Selected model AP {r.average_precision:.3f}')
    ax.axhline(base.average_precision,color=GRAY,ls='--',label=f'Prior AP {base.average_precision:.3f}')
    ax.scatter(r.recall,r.precision,color=ORANGE,zorder=5,label='Validation cutoff')
    lim=min(1.03,max(.02,1.28*max(q.precision.max(),base.average_precision,r.precision)))
    ax.set(xlim=(-.01,1.01),ylim=(-lim*.025,lim),xlabel='Recall',ylabel='Precision (zoom; endpoint omitted)');pct(ax);ax.legend(fontsize=9)
def main():
    (REPORTS/'figures').mkdir(exist_ok=True)
    qual=json.loads((REPORTS/'data_quality.json').read_text());s=read('split_summary.csv');el=read('window_eligibility.csv')
    ev=load_events();ec=read('incident_coverage.csv');model=read('validation_model_comparison.csv');sweep=read('validation_threshold_sweep.csv');tm=read('test_metrics.csv')
    r,default,base=[tm.iloc[i] for i in range(3)];pr=read('test_pr_curve.csv');roc=read('test_roc_curve.csv')
    p=read('test_predictions.csv',parse_dates=['window_end']);events=read('event_evaluation.csv',parse_dates=['reported_start','first_alert_window_end']);wl=read('alert_workload.csv')
    ag=pd.read_csv(PROCESSED/'sensor_15min_aggregates.csv.gz',parse_dates=['window_end'])
    d=read('daily_coverage.csv',parse_dates=['date'])
    fig,axs=plt.subplots(2,1,figsize=(12,6),sharex=True,layout='constrained')
    axs[0].bar(d.date,d.readings,color=BLUE,width=.9);axs[0].set(ylabel='Sensor readings',title='Actual source availability')
    axs[1].bar(d.date,d.valid_bins,color=TEAL,width=.9);axs[1].axhline(96,color=GRAY,ls='--',label='96 possible bins/day')
    axs[1].set(ylabel='Valid 15-min bins',xlabel='Source calendar date',title='Coverage varies; no gap filling');axs[1].legend()
    for a in axs:
        for e in ev.itertuples():a.axvline(e.start_time,color=ORANGE,lw=1.4,alpha=.8);dates(a)
    fig.suptitle('MetroPT-3 | source coverage and reported incident onsets',weight='bold');save(fig,'01_source_coverage.png')
    fig,ax=plt.subplots(figsize=(10,4.7),layout='constrained')
    counts=el.groupby('label_status').windows.sum().reindex(['eligible','insufficient_history','active_report','post_report_excluded','horizon_embargo']).dropna()
    labels={'eligible':'Eligible for modeling','insufficient_history':'Insufficient trailing history','active_report':'Active incident','post_report_excluded':'Post-incident buffer','horizon_embargo':'Horizon embargo'}
    b=ax.barh([labels[x] for x in counts.index],counts.values,color=[TEAL]+[GRAY]*(len(counts)-1));ax.invert_yaxis();ax.bar_label(b,labels=[f'{x:,}' for x in counts.values],padding=4);ax.set(xlim=(0,counts.max()*1.18),xlabel='15-minute decision windows',title='Window eligibility | mutually exclusive reasons');save(fig,'02_window_eligibility.png')
    fig,axs=plt.subplots(3,1,figsize=(12,7),sharex=True,layout='constrained')
    daily=ag[ag.valid_bin].set_index('window_end')[['TP3__mean15','Oil_temperature__mean15','Motor_current__mean15']].resample('D').mean()
    for a,c,title,units in zip(axs,daily.columns,['Pneumatic-panel pressure','Compressor oil temperature','Motor current'],['bar','°C','A']):
        a.plot(daily.index,daily[c],color=BLUE,lw=1.25);a.set(ylabel=units,title=title)
        for e in ev.itertuples():a.axvline(e.start_time,color=ORANGE,alpha=.7,lw=1)
    dates(axs[-1]);axs[-1].set_xlabel('Source calendar date');fig.suptitle('Daily means of valid 15-minute averages | gaps remain blank',weight='bold');save(fig,'03_sensor_time_series.png')
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
    a=np.arange(len(s));ax.bar(a,s.negative_windows,color=GRAY,label='No listed report in next 24h');ax.bar(a,s.positive_windows,bottom=s.negative_windows,color=TEAL,label='Report onset in next 24h')
    for i,row in s.iterrows():ax.text(i,row.windows+130,f'{row.windows:,} windows\n{row.positive_windows} positive · {row.reported_events} report(s)',ha='center',fontsize=10,weight='bold')
    ax.set(xticks=a,xticklabels=s.split.str.title(),ylim=(0,s.windows.max()*1.2),ylabel='Eligible windows',title='Chronological train / validation / test');ax.legend(fontsize=9);save(fig,'04_chronological_split.png')
    fig,ax=plt.subplots(figsize=(9,4.7),layout='constrained')
    bars=ax.bar(ec.event_id,ec.eligible_pre24h_windows,color=[TEAL,TEAL,BLUE,ORANGE]);ax.axhline(96,ls='--',color=GRAY,label='96 possible decisions / 24h')
    for i,row in ec.iterrows():ax.text(i,row.eligible_pre24h_windows+2,f'{row.eligible_pre24h_windows}/96\n{row.split.title()}',ha='center',fontsize=10,weight='bold')
    ax.set(ylim=(0,112),ylabel='Eligible pre-report windows',title='Only four reported incidents | incomplete pre-report coverage');ax.legend(loc='lower left');save(fig,'05_incident_coverage.png')
    fig,ax=plt.subplots(figsize=(10,5.3),layout='constrained')
    c=model.sort_values('average_precision');bar=ax.barh(c.model,c.average_precision,color=[TEAL if x else GRAY for x in c.selected]);ax.bar_label(bar,labels=[f'{x:.4f}' for x in c.average_precision],padding=4)
    ax.set(xlim=(0,min(1.15,max(.15,c.average_precision.max()*1.23))),xlabel='Validation average precision',title='Predefined models ranked on validation | one incident');save(fig,'06_model_comparison.png')
    fig,ax=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    k=sweep[sweep.alert_windows.gt(0)].sort_values('alert_windows');best=sweep[sweep.chosen].iloc[0]
    for c,col,name in [('precision',BLUE,'Precision'),('recall',ORANGE,'Recall'),('f2',TEAL,'F2')]:ax[0].plot(k.alert_windows,k[c],color=col,label=name)
    if best.alert_windows>0:ax[0].axvline(best.alert_windows,color=NAVY,ls='--',label='Selected point')
    ax[0].set(xscale='log',xlabel='Validation alert windows (log scale)',ylabel='Metric',ylim=(0,1.03),title='Validation F2 threshold selection');ax[0].legend(fontsize=9)
    ax[1].scatter(k.recall,k.precision,s=7,color=BLUE,alpha=.5);ax[1].scatter(best.recall,best.precision,s=65,color=ORANGE,label=f'Chosen F2 {best.f2:.3f}')
    ax[1].set(xlim=(0,1.02),ylim=(0,1.03),xlabel='Recall',ylabel='Precision',title='Validation precision–recall trade-off');ax[1].legend();save(fig,'07_validation_threshold.png')
    fig,ax=plt.subplots(1,3,figsize=(13,4.6),layout='constrained')
    for a,row,title in zip(ax,[r,default,base],['Validation-selected cutoff','Default 0.5','Prior no-warning baseline']):confusion(a,row,title)
    fig.suptitle('Later test period | confusion counts (log color scale)',weight='bold');save(fig,'08_test_confusion_matrices.png')
    fig,ax=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    pr_ax(ax[0],pr,r,base);ax[0].set_title('Window-level precision–recall')
    q=roc[roc.model.eq(r.model)];ax[1].plot(q.fpr,q.tpr,color=TEAL,label=f'AUC {r.roc_auc:.3f}');ax[1].plot([0,1],[0,1],ls='--',color=GRAY,label='Chance');ax[1].scatter(1-r.specificity,r.recall,color=ORANGE,label='Validation cutoff');ax[1].set(xlim=(0,1),ylim=(0,1.02),xlabel='False-positive rate',ylabel='True-positive rate',title='Window-level ROC');ax[1].legend(loc='lower right');save(fig,'09_test_pr_roc.png')
    fig,ax=plt.subplots(2,1,figsize=(12,6),sharex=True,layout='constrained')
    ax[0].scatter(p.window_end,p.score,s=4,color=BLUE,alpha=.55,label='Eligible score')
    ax[0].axhline(r.threshold,color=ORANGE,ls='--',label='Frozen cutoff');ax[0].set(ylabel='Model score',ylim=(-.025,1.035),title='Test scores | gaps are not scored');ax[0].legend()
    daily=read('test_daily_workload.csv',parse_dates=['date']);ax[1].bar(daily.date,daily.alerts,color=TEAL,width=.85,label='Alert windows');ax[1].set(ylabel='Alert windows/day',xlabel='Source date',title='Daily alert burden (eligible observations only)');ax[1].legend()
    for a in ax:
        for e in ev[ev.start_time.ge(pd.Timestamp('2020-07-01'))].itertuples():
            a.axvspan(e.start_time-pd.Timedelta(hours=24),e.start_time,color=ORANGE,alpha=.16,label='_nolegend_');a.axvline(e.start_time,color=ORANGE,ls=':')
        dates(a)
    save(fig,'10_test_score_timeline.png')
    fig,ax=plt.subplots(figsize=(10.4,4.6),layout='constrained')
    event=ev[ev.event_id.eq('E4')].iloc[0];t0=event.start_time;sub=p[p.event_id.eq('E4')&p.actual.eq(1)].copy()
    sub['hours_before_report']=(sub.window_end-t0).dt.total_seconds()/3600
    ax.scatter(sub.hours_before_report,sub.score,color=BLUE,s=22,label='Eligible pre-report score')
    flagged=sub[sub.selected_cutoff_alert.eq(1)];ax.scatter(flagged.hours_before_report,flagged.score,color=ORANGE,s=32,label='Flagged window',zorder=4)
    ax.axvline(0,color=NAVY,ls=':',label='Reported onset');ax.axhline(r.threshold,color=ORANGE,ls='--',label='Frozen cutoff')
    ax.set(xlim=(-24,1),ylim=(-.025,1.035),xlabel='Hours relative to reported onset',ylabel='Model score',title='Held-out report E4 | historical early-warning window');ax.legend(loc='best',fontsize=9)
    save(fig,'11_heldout_incident.png')
    fig,ax=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    a=np.arange(3);labels=['Validation\ncutoff','Default 0.5','Prior baseline']
    ax[0].bar(a,tm.tp,color=TEAL,label='Positive alert windows');ax[0].bar(a,tm.fp,bottom=tm.tp,color=GRAY,label='No-report alert windows');ax[0].set(xticks=a,xticklabels=labels,ylabel='Alert windows',title='Alert burden');ax[0].legend(fontsize=9)
    testwl=wl[wl.split.eq('test')];ax[1].bar(a,testwl.no_event_episodes,color=GRAY,label='No-event episodes');ax[1].bar(a,testwl.alert_episodes-testwl.no_event_episodes,bottom=testwl.no_event_episodes,color=TEAL,label='Episodes overlapping pre-report')
    ax[1].set(xticks=a,xticklabels=labels,ylabel='Contiguous alert episodes',title='Episode-level burden');ax[1].legend(fontsize=9);save(fig,'12_alert_workload.png')
    fig=plt.figure(figsize=(15,10),facecolor=BG,layout='constrained');g=fig.add_gridspec(4,4,height_ratios=[.35,.65,1.8,1.7])
    a=fig.add_subplot(g[0,:]);a.axis('off');a.text(0,.72,'Predictive maintenance | MetroPT-3',fontsize=29,weight='bold');a.text(0,.08,'REAL AIR-COMPRESSOR SENSOR DATA  •  HISTORICAL 24-HOUR REPORT-ONSET FORECAST',fontsize=12,color=GRAY)
    ee=events[(events.split.eq('test'))&(events.evaluation.eq('selected_validation_cutoff'))].iloc[0]
    entries=[('Raw sensor readings',f'{qual["raw_rows"]:,}','15 signals • one asset'),('Eligible decision windows',f'{qual["eligible_windows"]:,}','4-hour valid history'),('Test average precision',f'{r.average_precision:.3f}',f'Prior {base.average_precision:.3f}'),('Held-out report detected',f'{int(ee.detected_before_report)}/1',f'{int(ee.flagged_pre_report_windows)}/{int(ee.eligible_pre_report_windows)} positive windows flagged')]
    for i,(title,val,subtext) in enumerate(entries):
        a=fig.add_subplot(g[1,i]);a.set_facecolor('white');a.set(xticks=[],yticks=[]);[sp.set_visible(False) for sp in a.spines.values()]
        a.text(.04,.82,title,transform=a.transAxes,weight='bold',fontsize=11);a.text(.04,.33,val,transform=a.transAxes,weight='bold',fontsize=27,color=TEAL);a.text(.04,.08,subtext,transform=a.transAxes,color=GRAY,fontsize=9)
    a=fig.add_subplot(g[2,:2]);pr_ax(a,pr,r,base);a.set_title('Later test | window-level ranking',loc='left')
    a=fig.add_subplot(g[2,2:]);confusion(a,r,'Chosen threshold | log color')
    a=fig.add_subplot(g[3,:2]);a.scatter(sub.hours_before_report,sub.score,s=13,color=BLUE,label='Eligible');a.scatter(flagged.hours_before_report,flagged.score,s=24,color=ORANGE,label='Flagged');a.axhline(r.threshold,color=ORANGE,ls='--');a.axvline(0,color=NAVY,ls=':')
    a.set(xlim=(-24,1),ylim=(-.025,1.035),xlabel='Hours relative to reported onset',ylabel='Score',title='Held-out report E4');a.legend(fontsize=9)
    a=fig.add_subplot(g[3,2:]);a.axis('off')
    a.text(0,.95,'Interpretation',weight='bold',fontsize=16)
    lead=f'{ee.earliest_lead_hours:.2f} h earliest recorded lead.' if ee.detected_before_report else 'No eligible warning flagged before onset.'
    a.text(0,.78,f'{r.model}\n{lead}',weight='bold',fontsize=12,color=TEAL,va='top')
    a.text(0,.53,f'{int(r.tp)} positive and {int(r.fp):,} no-report alert windows.\nPrecision {r.precision:.1%}; recall {r.recall:.1%}.\n{int(r.fn)} positive windows missed.',fontsize=12,va='top')
    a.text(0,.20,'Only four reports, one held-out episode and one asset.\nNo prospective validation or safety-decision approval.',fontsize=11,va='top')
    save(fig,'13_predictive_maintenance_overview.png')
    fval=read('forecast_validation_comparison.csv');ftest=read('forecast_test_metrics.csv')
    fp=read('forecast_test_predictions.csv',parse_dates=['window_end']);f=fp.set_index('window_end').resample('D')[['actual_future_mean_c','model_forecast_c','persistence_forecast_c']].mean()
    fig,ax=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    c=fval.sort_values('mae_c',ascending=False);bars=ax[0].barh(c.model,c.mae_c,color=[TEAL if x else GRAY for x in c.best_ml_candidate])
    ax[0].bar_label(bars,labels=[f'{x:.3f}°C' for x in c.mae_c],padding=4)
    ax[0].set(xlim=(0,c.mae_c.max()*1.28),xlabel='Validation MAE (°C; lower is better)',title='One-hour oil-temperature forecast')
    for i,col,label,color in [(0,'actual_future_mean_c','Actual',NAVY),(1,'model_forecast_c','Best ML forecast',TEAL),(2,'persistence_forecast_c','Persistence',GRAY)]:
        ax[1].plot(f.index,f[col],label=label,color=color,lw=1.4,ls='--' if i==2 else '-')
    dates(ax[1]);ax[1].set(xlabel='Test date',ylabel='Daily mean of eligible targets (°C)',title='Later-period forecasts vs actual future means');ax[1].legend(fontsize=9)
    fig.suptitle('Exploratory secondary regression | sensor forecasting is not failure prediction',weight='bold');save(fig,'14_temperature_forecast.png')
    fig,ax=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    rm=ftest.iloc[0];rb=ftest.iloc[1];a=np.arange(2)
    ax[0].bar(a-.18,[rm.mae_c,rm.rmse_c],.36,color=TEAL,label='Best ML');ax[0].bar(a+.18,[rb.mae_c,rb.rmse_c],.36,color=GRAY,label='Persistence')
    ax[0].set(xticks=a,xticklabels=['MAE','RMSE'],ylabel='Temperature error (°C)',title='Untouched regression test metrics');ax[0].legend()
    ax[1].scatter(fp.actual_future_mean_c,fp.model_forecast_c,s=5,alpha=.25,color=TEAL,label='Best ML')
    bounds=[float(min(fp.actual_future_mean_c.min(),fp.model_forecast_c.min())),float(max(fp.actual_future_mean_c.max(),fp.model_forecast_c.max()))]
    ax[1].plot(bounds,bounds,ls='--',color=GRAY,label='Perfect forecast');ax[1].set(xlabel='Observed future mean (°C)',ylabel='Forecast (°C)',title='Future one-hour temperature forecast');ax[1].legend()
    save(fig,'15_forecast_test_diagnostics.png')
    print('Saved 15 diagnostic charts.',flush=True)
if __name__=='__main__':main()
