from app.components.themed_table import render_table
"""Read-only model evaluation from repository-generated artifacts."""
from pathlib import Path
import json
import html
import pandas as pd
import streamlit as st
from app.insights.theme_figures import themed_figure_bytes
st.session_state['_pp_active_page']='p4_'

ROOT=Path(__file__).resolve().parents[2]

@st.cache_data(show_spinner=False)
def read_csv(name):
    return pd.read_csv(ROOT/'reports'/'metrics'/name)

@st.cache_data(show_spinner=False)
def read_json():
    return json.loads((ROOT/'models'/'metadata.json').read_text(encoding='utf-8'))

@st.cache_data(show_spinner=False)
def read_text(relative):
    return (ROOT/relative).read_text(encoding='utf-8')

@st.cache_data(show_spinner=False)
def read_processed(name):
    return pd.read_csv(ROOT/'data'/'processed'/name)

def show_table(filename,caption):
    path=ROOT/'reports'/'metrics'/filename
    if not path.is_file():
        st.error(f'Evidence file not found: reports/metrics/{filename}. Regenerate it with the project evaluation scripts in scripts/.')
        return None
    frame=read_csv(filename)
    st.markdown(f'<p style="color:var(--ink)">{html.escape(caption)}</p>',unsafe_allow_html=True)
    render_table(frame,hide_index=True)
    return frame

def show_figure(filename,caption):
    path=ROOT/'reports'/'figures'/filename
    if not path.is_file():
        st.error(f'Evidence figure not found: reports/figures/{filename}. Regenerate it with the project evaluation scripts in scripts/.')
        return
    active_theme=getattr(st.context,'theme',{}) or {}
    dark=active_theme.get('type')=='dark' or st.session_state.get('dark_mode',False)
    st.image(themed_figure_bytes(path.read_bytes(),dark),alt=caption,width='stretch')
    st.markdown(f'<p style="color:var(--ink)">{html.escape(caption)}</p>',unsafe_allow_html=True)

def regression(task,label,unit,metadata):
    st.subheader(label)
    frame=show_table(f'model_comparison_{task}.csv','Held-out comparison; `is_selected` marks the chosen pipeline.')
    if frame is not None and not frame.empty:
        selected=frame[frame['is_selected'].astype(bool)]
        baseline=frame[frame['model'].astype(str).str.contains('mean',case=False)]
        if not selected.empty:
            row=selected.iloc[0]; chosen=str(metadata[task]['selected_model']).replace('_',' ').title(); mae=float(row['test_mae'])
            if not baseline.empty:
                base=float(baseline.iloc[0]['test_mae']); gain=(1-mae/base)*100 if base else 0
                st.write(f"{chosen} has the lowest selected test MAE in this comparison: {mae:.3g} {unit}, {gain:.1f}% lower than the mean baseline. This describes average absolute test error, not a per-user guarantee.")
            else:st.write(f"{chosen} test MAE is {mae:.3g} {unit}; lower MAE means smaller average absolute error on the held-out split.")
    show_figure(f'model_comparison_mae_{task}.png',f'{label} mean absolute error across candidate models.')
    show_figure(f'predicted_vs_actual_{task}.png',f'{label} predictions compared with held-out actual values.')
    show_figure(f'residual_hist_{task}.png',f'{label} held-out residual distribution.')
    for group in ('os','device_model','behavior_class'):
        show_table(f'residuals_{task}_by_{group}.csv',f'{label} residuals grouped by {group.replace("_"," ")}.')

def render():
    st.title('Model Evaluation')
    st.markdown('<p style="color:var(--ink)">Evidence and measured performance from the training and evaluation outputs. Lower error is better; interval coverage measures uncertainty calibration.</p>',unsafe_allow_html=True)
    tabs=st.tabs(['Dataset & limits','Regression models','Explainability','Profiles','Risk layer','What-if planner','Testing','Lab evaluation'])
    metadata=read_json()
    with tabs[0]:
        st.subheader('Dataset and limitations')
        show_table('eda_ds1_summary.csv','Descriptive summary of the primary daily aggregate dataset.')
        show_table('eda_ds1_correlation.csv','Pairwise correlations; high correlation means feature attribution is not causal.')
        show_table('eda_ds1_behavior_class_bands.csv','Observed behavior bands used for descriptive analysis.')
        show_table('eda_ds2_profile.csv','Optional extension dataset summary; not used to imply additional planner controls.')
        show_figure('eda_ds1_device_counts.png','Device model counts in the primary dataset.')
        show_figure('eda_ds1_distributions.png','Distributions of the recorded daily metrics.')
        show_figure('eda_ds1_usage_vs_battery.png','Observed usage compared with daily battery use.')
        show_figure('eda_ds1_correlation.png','Correlation heatmap across dataset features.')
        train=ROOT/'data'/'processed'/'ds1_train.csv';test=ROOT/'data'/'processed'/'ds1_test.csv'
        if train.exists() and test.exists():
            st.write(f'Processed split sizes: train {len(read_processed("ds1_train.csv")):,} rows; test {len(read_processed("ds1_test.csv")):,} rows.')
        st.info('Data are daily aggregate and simulated. The model is not a sensor feed; results can shift with the sampled population and its strong feature correlations.')
    with tabs[1]:
        st.write('Each test metric comes from its corresponding model-comparison CSV; the chosen architecture comes from `models/metadata.json`.')
        for task,label,unit in [('battery','Battery Drain','mAh'),('data','Data Consumption','MB'),('screen_time','Screen Time','hours')]:
            regression(task,label,unit,metadata)
    with tabs[2]:
        st.write('SHAP summarizes how model inputs contribute to a prediction. Correlated usage features can share credit; these values do not establish real-world causes.')
        show_table('shap_rank_stability.csv','Rank stability compares feature importance across the training and test samples.')
        for task,label in [('battery','Battery Drain'),('data','Data Consumption'),('screen_time','Screen Time')]:
            st.subheader(label)
            show_table(f'shap_importance_{task}.csv',f'Global mean absolute SHAP importance for {label.lower()}.')
            show_figure(f'shap_summary_{task}.png',f'{label} SHAP distribution across evaluation examples.')
            show_figure(f'shap_bar_{task}.png',f'{label} global mean absolute SHAP values.')
            show_figure(f'shap_local_{task}.png',f'{label} local explanation example from the saved report.')
    with tabs[3]:
        st.write('Clustering is retrospective profile analysis. It does not feed either forecast page.')
        show_table('clustering_k_selection.csv','Candidate cluster counts and unsupervised selection criteria.')
        show_table('clustering_quality.csv','Clustering quality on train and test splits.')
        show_table('clustering_profiles_train.csv','Neutral profile sizes and original-unit train summaries.')
        show_table('clustering_profiles_test.csv','Neutral profile sizes and original-unit test summaries.')
        show_table('clustering_vs_behavior_class.csv','Profile labels compared with the dataset behavior class; association is not identity.')
        show_figure('clustering_k_selection.png','Cluster-count selection curve.')
        show_figure('clustering_centroids.png','Centroids in original input units.')
        show_figure('clustering_pca.png','Two-dimensional PCA projection of usage profiles.')
    with tabs[4]:
        risk_path=ROOT/'reports'/'metrics'/'risk_classification.csv'
        if risk_path.is_file():
            all_risk=read_csv('risk_classification.csv')
            percentiles=sorted(all_risk['budget_percentile'].dropna().unique().tolist())
            chosen=st.select_slider('Budget percentile',options=percentiles,key='risk_p_filter')
            st.caption('Classification precision, recall, F1 and Brier score depend on the selected budget percentile.')
            render_table(all_risk[all_risk['budget_percentile']==chosen],hide_index=True)
        else:
            all_risk=pd.DataFrame();st.error('Evidence file not found: reports/metrics/risk_classification.csv. Regenerate it with the project risk evaluation script.')
        show_table('risk_calibration.csv','Predicted overrun probabilities compared with observed rates.')
        show_table('risk_interval_coverage.csv','Nominal prediction interval levels compared with empirical coverage.')
        show_table('risk_level_outcomes.csv','Observed exceedance rates across the safe, watch and likely-exceed bands.')
        coverage=read_csv('risk_interval_coverage.csv')
        if not coverage.empty:
            row=coverage.iloc[0];delta=float(row['empirical_coverage'])-float(row['nominal_level'])
            direction='under-covers' if delta<0 else 'over-covers'
            st.write(f"For the first reported task/level, empirical coverage {direction} nominal coverage by {abs(delta)*100:.1f} percentage points. Review each row for task-specific differences.")
        show_figure('risk_f1_by_budget.png','F1 score across evaluated budget thresholds.')
        for task,label in [('battery','Battery'),('data','Data'),('screen_time','Screen time')]:show_figure(f'risk_reliability_{task}.png',f'{label} overrun probability reliability diagram.')
        show_figure('risk_interval_coverage.png','Empirical interval coverage against its nominal level.')
    with tabs[5]:
        show_table('planner_solvability.csv','Share of over-budget evaluation cases with a feasible engine plan.')
        show_table('planner_lever_usage.csv','Frequency of the planner levers in evaluated scenarios.')
        show_table('planner_followthrough_check.csv','Screen follow-through bounds applied to candidate plans.')
        show_table('planner_whatif_cases.csv','Saved what-if scenario inputs and post-plan predictions.')
        show_figure('planner_solvability.png','Planner solvability by operating mode and budget setting.')
        show_figure('planner_lever_usage.png','Distribution of selected adjustment levers.')
        show_figure('planner_cost_distribution.png','Action-cost distribution of evaluated scenarios.')
    with tabs[6]:
        for path,title in [('reports/testing_evidence/test_inventory.txt','Collected test inventory'),('reports/testing_evidence/pytest_full_run.txt','Latest saved pytest run'),('reports/testing_evidence/fresh_clone_check.txt','Fresh-clone verification')]:
            st.subheader(title)
            try:st.code(read_text(path)[-12000:])
            except OSError:st.error(f'Evidence file not found: {path}. Regenerate it with `python scripts/save_test_evidence.py` or `python scripts/check_fresh_clone.py`.')
    with tabs[7]:
        st.write('Seeded extension evaluations are read from ext_*.csv evidence. They use held-out rows and injected synthetic bias; they do not establish personal validation.')
        recovery=show_table('ext_calibration_recovery.csv','Personal-factor error and bootstrap coverage by injected bias and history length.')
        if recovery is not None and not recovery.empty:
            st.write(f"Across these settings, mean absolute factor error averaged {recovery['mean_abs_factor_error'].mean():.3f}; bootstrap coverage ranged {recovery['bootstrap_90_coverage'].min():.0%}–{recovery['bootstrap_90_coverage'].max():.0%}.")
        trust=show_table('ext_trust_validity.csv','Held-out MAE and RMSE grouped by transparent trust label; label is not an accuracy guarantee.')
        if trust is not None and not trust.empty:
            low=trust[trust.trust_label=='Low'];high=trust[trust.trust_label=='High']
            if low.empty or high.empty:st.write('This test split has too few cases in Low or High to compare error ordering.')
            else:
                supported=all(float(low[low.task==task].mae.iloc[0])>float(high[high.task==task].mae.iloc[0]) for task in ('battery','data') if not low[low.task==task].empty and not high[high.task==task].empty)
                st.write('Low-label cases had larger errors in both resources on this split.' if supported else 'The claim that Low-label cases have larger errors is not supported on this split; labels communicate domain and nearby-example support only.')
        sens=show_table('ext_sensitivity_sanity.csv','Share of held-out examples where a +20% screen-time input increased predicted battery mAh.')
        if sens is not None and not sens.empty:
            row=sens.iloc[0];st.write(f"The battery prediction increased in {row['positive_response_share']:.0%} of tested rows; median change was {row['median_delta_mah']:.1f} mAh.")
        interval=show_table('ext_interval_honesty.csv','Standard and personal-factor-adjusted 90% interval coverage under injected bias.')
        if interval is not None and not interval.empty:
            d=float(interval['difference'].mean());st.write(f"Across simulated users, calibrated interval coverage was {abs(d):.1%} {'higher' if d>0 else 'lower' if d<0 else 'the same as'} standard coverage on average. This is a simulation check, not per-user evidence.")

render()
