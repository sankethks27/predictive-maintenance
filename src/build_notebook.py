"""Create, execute and export the project notebook with genuine outputs."""
import argparse,os
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from .prepare import ROOT

def create_notebook():
    md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
    cells=[
md("""# Project 17 — Predictive Maintenance
**Phase 21 | Advanced | Real industrial sensor data, machine learning and time series**

**Business question:** Can trailing sensor readings distinguish a window before a reported air-compressor incident from a window with no reported onset in the following 24 hours? This is an offline historical benchmark, not a safe or approved maintenance or train-control system.

Data: MetroPT-3 (Davari, Veloso, Ribeiro and Gama; UCI DOI 10.24432/C5VW3R), real air-production unit sensor readings from one operating metro train. The original archive and source PDF are included; four company air-leak reports from the UCI dataset description are transcribed into a separate event table. No raw failure-label column exists. CC BY 4.0 attribution is included."""),
code("""from pathlib import Path
import sys
ROOT=Path.cwd()
if not (ROOT/'src').exists(): ROOT=ROOT.parent
sys.path.insert(0,str(ROOT))
import pandas as pd
import numpy as np
from IPython.display import display, Image
from src.prepare import prepare, REPORTS, PROCESSED, FEATURES, TARGET, config, load_events
from src.model import train
from src.forecast import run as forecast
from src.visualize import main as charts
from src.predict import replay_classification,replay_forecast,load_saved
def table(name): display(pd.read_csv(REPORTS/name))
def chart(name): display(Image(filename=str(REPORTS/'figures'/name)))
cfg=config()
aggregates, known, quality=prepare()
display(pd.Series(quality).to_frame('value'))
table('column_audit.csv')"""),
md("""## 1. Sensor data and temporal integrity
Verify the original archive, CSV and documentation SHA-256. Seven analog and eight digital signals, 1,516,948 records, unique sorted timestamps and no missing cells. Source index increments by 10 and is not a predictor. Source actual sampling median 10 seconds; irregular logging and long gaps exist. Aggregate data into right-labeled 15-minute intervals [t−15 min, t), so timestamp t represents a decision after the last interval closes. Preserve all 20,464 time bins, including empty bins. Require at least 45 source readings for a valid bin; no interpolation, forward fill, backfill or invented telemetry."""),
code("""display(load_events())
table('monthly_readings.csv')
display(pd.read_csv(REPORTS/'sampling_interval_counts.csv').head(12))
table('window_eligibility.csv')"""),
md("""## 2. Causal feature engineering and horizon label
Use current completed-bin analog means, variability, extrema; digital means; trailing 1-hour and 4-hour means, analog 4-hour std and one-hour changes. 88 features; all sensor inputs at or before decision t. Require 16 consecutive valid bins. Define a positive window if a listed incident START occurs strictly after t and within 24 hours, not if already active. Exclude active and 24-hour post-report periods, boundary and end-of-record label embargo, insufficient history. Negative means no listed report in horizon, not guaranteed normal operation. Only four incidents; their timestamps are report-derived, one starts at midnight potentially day-level. The E2 source maintenance note conflicts with the interval; use start/end as reported."""),
code("""print('Features:',len(FEATURES))
display(known[['window_end','split','event_id',TARGET]+FEATURES[:4]].head())
table('incident_coverage.csv')
assert known[FEATURES].notna().all().all()
assert set(FEATURES).isdisjoint({'window_end','event_id','split',TARGET})"""),
md("""## 3. Time-aware evaluation and exploratory data analysis
Training: before June 2020 (two reports); validation: June (one report); test: July onward (one report). Use a 24-hour label embargo before each split boundary and source end. Prior sensor history may cross backward over a boundary; future target labels may not. The model can access earlier observations, but never validation or test labels for training. No random row split. Correlated rolling windows are not independent faults."""),
code("""table('split_summary.csv')
features=pd.read_csv(REPORTS/'training_feature_summary.csv')
display(features.head(10))
assert known[known.split.eq('train')].window_end.max()<known[known.split.eq('validation')].window_end.min()
assert known[known.split.eq('validation')].window_end.max()<known[known.split.eq('test')].window_end.min()"""),
md("""## 4. Model comparison
Seven predefined methods: prior/no-warning baseline, unweighted logistic, weighted logistic, weighted random forest, weighted extra trees, weighted histogram gradient boosting, normal-reference isolation forest. Fit only on training windows. Standard scaling inside logistic pipelines. Isolation forest trains on no-report training windows (not certified normal); convert its anomaly score to an empirical training-reference percentile for ranking. Select highest validation average precision among non-baselines. Candidate and cutoff use the same validation month, with only one report; results are fragile."""),
code("""classification=train(known)
table('validation_model_comparison.csv')
print('Selected classification model:',classification['selected_model'])"""),
md("""## 5. Separate exploratory one-hour sensor forecast
After observing the limitations of the classification benchmark, add a separate regression endpoint: mean oil temperature across the four complete future 15-minute bins (next hour). Training and validation targets may not cross split boundaries. Require all 4 future bins valid and the same 4-hour past feature history. Compare training-fitted Ridge, random forest regressor and histogram gradient boosting regressor; persistence = trailing one-hour mean. Select best ML candidate by validation MAE and explicitly compare it with persistence. This endpoint does not estimate failure probability or remaining useful life."""),
code("""forecast_meta=forecast(aggregates)
table('forecast_split_summary.csv')
table('forecast_validation_comparison.csv')
table('forecast_test_metrics.csv')
charts()
for f in ['01_source_coverage.png','02_window_eligibility.png','03_sensor_time_series.png','04_chronological_split.png','05_incident_coverage.png','06_model_comparison.png']: chart(f)"""),
md("""## 6. Frozen validation cutoff
Select F2-maximizing cutoff (recall weighted, ties use higher score). It is an educational threshold, not an operating rule. Report actual validation metrics and workload. Average precision is a ranking statistic; score is not a verified risk probability."""),
code("""table('validation_cutoff_metrics.csv')
sweep=pd.read_csv(REPORTS/'validation_threshold_sweep.csv')
display(sweep[sweep.chosen])
chart('07_validation_threshold.png')"""),
md("""## 7. Later test: failure forecast
Evaluate the selected classifier at frozen threshold and default 0.5, plus the majority baseline. AP, ROC-AUC, confusion counts, precision, recall, F1/F2, workload. With rare positive windows, high accuracy may simply predict no event. The selected model actually underperforms the baseline in test ranking and misses the only held-out report. We do not invert or retune test scores, and do not hide the negative result."""),
code("""table('test_metrics.csv')
for f in ['08_test_confusion_matrices.png','09_test_pr_roc.png','10_test_score_timeline.png']:chart(f)"""),
md("""## 8. Report-level evaluation and alert burden
A report is detected only when at least one eligible prior-24-hour decision is flagged before recorded onset. Earliest lead is recorded if detected; no lead time if missed. Count contiguous flagged eligible 15-minute windows as alert episodes. An episode with no positive labeled window is a no-reported-event episode, not a verified false safety alarm. Missing intervals break episodes; eligible days mean observed window-time/96, not calendar days. One held-out report cannot support a generalizable episode recall rate or iid confidence interval."""),
code("""table('event_evaluation.csv')
table('alert_workload.csv')
chart('11_heldout_incident.png')
chart('12_alert_workload.png')"""),
md("""## 9. Auxiliary forecast outputs
Report MAE in °C, RMSE in °C, R² and mean error against the next-hour average. The target is available only retrospectively; neither it nor any future sensor value enters predictors. This exercise is separate from incident prediction."""),
code("""table('forecast_test_metrics.csv')
chart('14_temperature_forecast.png')
chart('15_forecast_test_diagnostics.png')"""),
md("""## 10. Reproducibility and conclusion
Replay held-out predictions using saved artifact hashes and pinned scikit-learn version. The benchmark is useful because it reveals limited cross-incident generalization, not because it supplies an accurate warning system. The four reports, one asset, incomplete observations, post hoc report labels, correlated windows, and unknown onset and maintenance timing preclude safety or facility decisions. The added temperature forecast is exploratory and is not a proxy for failure prediction."""),
code("""print('Replayed classification:',replay_classification())
print('Replayed forecast:',replay_forecast())
m,meta=load_saved();assert list(m.feature_names_in_)==FEATURES
r=pd.read_csv(REPORTS/'test_metrics.csv').iloc[0]
assert quality['raw_rows']==1516948 and quality['eligible_windows']==13821
assert (r.tn,r.fp,r.fn,r.tp)==(1724,2295,52,0)
chart('13_predictive_maintenance_overview.png')
print('Notebook reconciliation checks: PASS')"""),
md("""## Files and responsible next steps
See README, data dictionary, methodology, model card, findings, fault-report attribution, original archive, processed data, source modules, saved models and automated tests. For prospective industrial research, collect independent equipment and timestamped work orders, verify outcome onset and confirmed normal periods, account for exposure/gaps, validate across multiple future failures and assets, and obtain qualified engineering and safety review. Do not operate equipment or schedule maintenance using this project.""")
    ]
    return nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','file_extension':'.py','mimetype':'text/x-python'}})
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--execute",action="store_true");ap.add_argument("--kernel",default="python3");ap.add_argument("--in-process",action="store_true")
    args=ap.parse_args();n=create_notebook()
    if args.execute:
        if args.in_process:
            shell=InteractiveShell.instance();cwd=Path.cwd();os.chdir(ROOT)
            try:
                index=0
                for c in n.cells:
                    if c.cell_type!="code":continue
                    index+=1;print(f"Executing cell {index}",flush=True)
                    with capture_output(stdout=True,stderr=True,display=True) as captured:
                        r=shell.run_cell(c.source,store_history=True)
                    if not r.success:raise RuntimeError(f"Cell {index} failed: {captured.stdout} {captured.stderr}") from (r.error_before_exec or r.error_in_exec)
                    c.execution_count=index;c.outputs=[]
                    if captured.stdout:c.outputs.append(nbf.v4.new_output("stream",name="stdout",text=captured.stdout))
                    if captured.stderr:c.outputs.append(nbf.v4.new_output("stream",name="stderr",text=captured.stderr))
                    for rich in captured.outputs:c.outputs.append(nbf.v4.new_output("display_data",data=rich.data,metadata=rich.metadata or {}))
            finally:os.chdir(cwd)
            n.metadata["execution_method"]="In-process IPython shell; genuine saved cell outputs; external kernel sockets unavailable in builder."
        else:
            n=NotebookClient(n,timeout=600,kernel_name=args.kernel,resources={"metadata":{"path":str(ROOT)}}).execute()
            n.metadata["execution_method"]="External Jupyter kernel via nbclient"
        n.metadata["kernelspec"]={"display_name":"Python 3","language":"python","name":"python3"}
        assert all(o.get("output_type")!="error" for c in n.cells if c.cell_type=="code" for o in c.outputs)
    target=ROOT/"notebooks/Predictive_Maintenance.ipynb";target.parent.mkdir(exist_ok=True)
    nbf.validate(n);nbf.write(n,target)
    if args.execute:
        html,_=HTMLExporter(template_name="lab").from_notebook_node(n,resources={"metadata":{"name":"Predictive_Maintenance"}})
        (ROOT/"reports/Predictive_Maintenance.html").write_text(html,encoding="utf-8")
    print(f"Saved {len(n.cells)} cells, executed {sum(bool(c.get('execution_count')) for c in n.cells if c.cell_type=='code')} code cells.")
if __name__=="__main__":main()
