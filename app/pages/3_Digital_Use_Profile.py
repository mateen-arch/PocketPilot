import streamlit as st
st.session_state['_pp_active_page']='p3_'
import pandas as pd
from app.components.profile_charts import percentile_svg,radar_svg
from app.state import get_artifacts,is_stale,make_record
from pocketpilot.inference.predictor import profile,profile_history
from pocketpilot.inference.validation import parse_history_csv

@st.cache_data(show_spinner=False)
def parse_upload(raw:bytes):
    return parse_history_csv(raw)

st.title('Digital Use Profile')
st.markdown('<p style="color:var(--ink)">Look back at daily patterns in the reference data. Profiles are retrospective and never feed a forecast.</p>',unsafe_allow_html=True)
manual,history=st.tabs(['Manual entry','CSV history'])
with manual:
    with st.form('p3_manual_form'):
        c1,c2=st.columns(2)
        app_minutes=c1.number_input('App use (min/day)',1.,1440.,240.,key='p3_obs_app')
        screen_hours=c1.number_input('Screen-on time (h/day)',.1,24.,5.,key='p3_obs_screen')
        battery=c2.number_input('Battery drain (mAh/day)',1.,10000.,1800.,key='p3_obs_bat')
        data=c2.number_input('Mobile data (MB/day)',1.,100000.,1000.,key='p3_obs_data')
        classify=st.form_submit_button('Classify observed days',key='p3_classify_btn')
    observed={'app_usage_min':app_minutes,'screen_on_hours':screen_hours,'battery_mah':battery,'data_mb':data}
    if classify:
        try:
            result=profile(get_artifacts(),observed)
            st.session_state.p3_manual_result=make_record(observed,result)
        except ValueError as error:
            st.error(str(error))
    record=st.session_state.get('p3_manual_result')
    if record:
        if is_stale(record,observed):st.warning('Inputs changed since this profile. Press Classify observed days to update.')
        result=record.engine_result;label=result['profile_label']
        st.subheader('Assigned profile')
        st.success(f'Assigned Behavioral Persona: {label}')
        st.info('Profiles describe usage intensity in simulated reference data and are not a health or addiction assessment.')
        st.markdown('### Percentile position')
        st.markdown(percentile_svg(result['percentile_report']),unsafe_allow_html=True)
        st.caption('Percentiles compare each observed value with the processed training reference distribution.')
        st.markdown('### Your profile and reference centroids')
        st.markdown(radar_svg(record.inputs_snapshot,result['centroid_table'],label),unsafe_allow_html=True)
        compare=result['centroid_table'].copy()
        compare.loc['Your observed day']=[record.inputs_snapshot[m] for m in compare.columns]
        st.dataframe(compare,hide_index=False)
        st.caption('The radar scales each measure against its highest value in the displayed comparison; the table shows original units.')
with history:
    st.write('Upload daily aggregates. Required columns are app_usage_min, screen_on_hours, battery_mah and data_mb. An optional date column is accepted.')
    uploaded=st.file_uploader('Daily history CSV',type=['csv'],key='p3_file_upload')
    if uploaded is not None:
        try:
            frame=parse_upload(uploaded.getvalue())
            result=profile_history(get_artifacts(),frame)
            st.subheader('Average profile')
            st.success(result['average_profile']['profile_label'])
            st.markdown(percentile_svg(result['average_profile']['percentile_report']),unsafe_allow_html=True)
            st.subheader('Share of days by profile')
            shares=pd.DataFrame([{'Persona':name,'Share of days':share} for name,share in result['label_shares'].items()])
            st.dataframe(shares,hide_index=True)
            labels=pd.DataFrame({'Date':frame['date'] if 'date' in frame.columns else range(1,len(frame)+1),'Persona':result['row_labels']})
            st.subheader('Daily profile labels')
            st.dataframe(labels,hide_index=True)
            st.download_button('Download row labels',labels.to_csv(index=False),file_name='pocketpilot_profile_labels.csv',mime='text/csv')
            metric_cols=['app_usage_min','screen_on_hours','battery_mah','data_mb']
            date_col='date' if 'date' in frame.columns else None
            trend=frame[metric_cols].copy()
            trend['Day']=frame[date_col] if date_col else range(1,len(frame)+1)
            trend['Persona']=result['row_labels']
            long=trend.melt(id_vars=['Day','Persona'],var_name='Metric',value_name='Daily total')
            import plotly.express as px
            fig=px.line(long,x='Day',y='Daily total',color='Persona',facet_col='Metric',facet_col_wrap=2,markers=True,title='Observed daily totals by assigned profile')
            fig.update_layout(height=620,legend_title_text='Neutral profile label')
            st.plotly_chart(fig,width='stretch')
            with st.expander('Rows and profile assignments'):
                st.dataframe(pd.concat([frame.reset_index(drop=True),pd.DataFrame({'Persona':result['row_labels'],'Cluster':result['cluster_ids']})],axis=1),hide_index=True)
        except ValueError as error:
            st.error(f'Could not read this history: {error}')
st.info('Profiles describe usage intensity in simulated reference data and are not a health or addiction assessment.')
