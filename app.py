from pathlib import Path
import json
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from model import clean_features, FEATURES, NUM, RANGES

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='ICU Availability Research', page_icon='🏥', layout='wide')
st.markdown('''<style>[data-testid="stMetric"] {border:1px solid #b8c9d8;border-radius:12px;padding:12px;} </style>''', unsafe_allow_html=True)
@st.cache_resource
def load_model():
    return joblib.load(ROOT/'model.joblib')
def predict(df):
    return load_model().predict_proba(clean_features(df))[:,1]
def category(p):
    return np.select([p<.10,p<.30],['Lower','Moderate'],default='Higher')
colors={'Lower':'#2878b8','Moderate':'#c58a18','Higher':'#8055a5'}
labels=['Age (years)','Triage level','Heart rate (bpm)','Respiratory rate (/min)','Systolic BP (mmHg)','SpO2 (%)','Temperature (°C)','GCS score','Lactate','Creatinine','Comorbidity count']
defaults=[45,3,85,18,120,97,37.,15,1.5,1.,1]
st.title('ICU Bed Availability Research')
st.caption('Healthcare analytics • Short-stay prediction • Machine learning prototype')
st.warning('Educational research only. Predicts encounters ending within 24 hours of arrival, not actual ICU discharge or available beds. Not for clinical decisions.')
with st.sidebar:
    st.header('Data source')
    file=st.file_uploader('Upload admission features (CSV)',type='csv')
    st.download_button('Download 50 fictional admissions',(ROOT/'demo_patients.csv').read_bytes(),'demo_patients.csv','text/csv')
    st.caption('Use fictional or authorized de-identified data only.')
    sort=st.checkbox('Sort by probability',value=True)
try:
    df=pd.read_csv(file if file is not None else ROOT/'demo_patients.csv')
    missing=set(FEATURES)-set(df.columns)
    if missing or df.empty: raise ValueError('Missing columns: '+', '.join(sorted(missing)) if missing else 'Empty CSV')
    p=predict(df)
except Exception as exc:
    st.error(f'Unable to predict: {exc}'); st.stop()
m=json.loads((ROOT/'metrics.json').read_text())
result=pd.DataFrame({'Admission':range(1,len(p)+1),'Probability (%)':p*100,'Category':category(p)})
if sort: result=result.sort_values('Probability (%)',ascending=False)
st.info('Fictional demonstration admissions' if file is None else 'Uploaded admissions')
overview, individual, evaluation, about=st.tabs(['Prediction dashboard','Individual admission','Model evaluation','About the project'])
with overview:
    a,b,c,d=st.columns(4)
    a.metric('Admissions',len(p)); b.metric('Expected short stays',f'{p.sum():.2f}'); c.metric('Mean probability',f'{p.mean():.1%}'); d.metric('Highest probability',f'{p.max():.1%}')
    st.caption('Expected count sums model probabilities; it is not a bed count. Probabilities may be miscalibrated.')
    a,b=st.columns(2)
    with a:
        st.subheader('Probability distribution')
        fig,ax=plt.subplots(figsize=(6,3)); ax.hist(p*100,bins=np.arange(0,101,10),color='#2878b8',edgecolor='white'); ax.set(xlabel='Estimated probability (%)',ylabel='Admissions',xlim=(0,100)); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    with b:
        st.subheader('Prediction categories')
        counts=result.Category.value_counts().reindex(colors,fill_value=0)
        fig,ax=plt.subplots(figsize=(6,3)); ax.bar(counts.index,counts.values,color=list(colors.values())); ax.set_ylabel('Admissions'); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.caption('Illustrative probability bands: Lower <10%, Moderate 10–<30%, Higher ≥30%. These are not clinical risk or discharge recommendations.')
    st.subheader('Admission-level predictions')
    fig,ax=plt.subplots(figsize=(12,4)); ax.bar(range(len(result)),result['Probability (%)'],color=result.Category.map(colors)); ax.set(xlabel='Admissions (display order)',ylabel='Probability (%)',ylim=(0,100)); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.dataframe(result.style.map(lambda v:f'color: {colors[v]}; font-weight: bold',subset=['Category']).format({'Probability (%)':'{:.2f}'}),hide_index=True,use_container_width=True)
    st.download_button('Export predictions',result.to_csv(index=False),'predictions.csv','text/csv')
with individual:
    st.subheader('Explore a fictional admission')
    st.caption('Enter fictional values only. This form is a model demonstration, not a clinical assessment.')
    with st.form('patient'):
        cols=st.columns(3); row={}
        for i,(key,label,bounds,default) in enumerate(zip(NUM,labels,RANGES,defaults)):
            with cols[i%3]:
                if isinstance(default,float): row[key]=st.number_input(label,float(bounds[0]),float(bounds[1]),float(default),step=.1)
                else: row[key]=st.number_input(label,int(bounds[0]),int(bounds[1]),int(default))
        row['gender']=st.selectbox('Gender',['Female','Male']); row['arrival_mode']=st.selectbox('Arrival mode',['Walk-in','Ambulance','Referral'])
        submitted=st.form_submit_button('Estimate short-stay probability')
    if submitted:
        q=float(predict(pd.DataFrame([row]))[0]); st.metric('Estimated probability',f'{q:.1%}'); st.progress(q); st.caption('Illustrative category: '+category(np.array([q]))[0])
with evaluation:
    st.subheader('Held-out test performance')
    a,b,c=st.columns(3); a.metric('ROC-AUC',f"{m['test_roc_auc']:.3f}"); b.metric('Average precision',f"{m['test_average_precision']:.3f}"); c.metric('Recall at 0.5',f"{m['test_recall_at_0.5']:.1%}")
    st.warning('At the default threshold, only 1 of 40 positive test encounters was identified. Not suitable for operational use.')
    a,b=st.columns(2)
    with a:
        st.subheader('Confusion matrix')
        cm=np.array(m['confusion_matrix']); fig,ax=plt.subplots(figsize=(5,4)); ax.imshow(cm,cmap='Blues'); ax.set_xticks([0,1],['Over 24h','Within 24h']); ax.set_yticks([0,1],['Over 24h','Within 24h']); ax.set(xlabel='Predicted',ylabel='Actual');
        for i in range(2):
            for j in range(2): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else '#17324D')
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    with b:
        st.subheader('Validation model comparison')
        scores=pd.DataFrame(m['models']).T['validation_average_precision']; fig,ax=plt.subplots(figsize=(5,4)); ax.barh(scores.index,scores.values,color='#2878b8'); ax.set(xlim=(0,1),xlabel='Average precision'); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.subheader('Probability error (Brier score)')
    st.bar_chart(pd.DataFrame({'Brier score':[m['test_brier'],m['baseline_brier']]},index=['Selected model','Training prevalence baseline']))
    st.caption('Lower Brier score is better. Selected model: '+m['selected']+'. Test set: '+str(m['split_sizes'][2])+' encounters.')
with about:
    st.subheader('Data preparation'); a,b,c=st.columns(3); a.metric('Original records',m['raw_rows']); b.metric('Usable records',m['usable_rows']); c.metric('Removed records',m['raw_rows']-m['usable_rows'])
    st.write('Duplicate and conflicting records were removed; numeric ranges and categories were standardized. Missing features are imputed using training data.')
    st.image(str(ROOT/'length_of_stay.png'),caption='Length of stay distribution')
    st.write('The dataset does not identify ICU occupancy or discharge. External validation and calibration are required before operational use. The 50 demo admissions are synthetic and are not evaluation data.')
