import pandas as pd
import numpy as np
NUM = ['age','triage_level','heart_rate','resp_rate','bp_systolic','spo2','temperature','gcs_score','lactate','creatinine','comorbidity_count']
CAT = ['gender','arrival_mode']
FEATURES = NUM + CAT
RANGES = [(0,120),(1,5),(20,250),(4,80),(40,260),(50,100),(30,45),(3,15),(0,30),(0,20),(0,30)]
def clean_features(df):
    x = df[FEATURES].copy()
    x['age'] = x.age.astype(str).str.extract(r'^\s*(\d+(?:\.\d+)?)')[0]
    for c,(lo,hi) in zip(NUM,RANGES):
        x[c] = pd.to_numeric(x[c],errors='coerce')
        if c == 'temperature':
            mask = x[c].between(86,113)
            x.loc[mask,c] = (x.loc[mask,c]-32)*5/9
        x[c] = x[c].where(x[c].between(lo,hi))
    x['gender'] = x.gender.astype(str).str.strip().str.lower().map({'m':'Male','male':'Male','f':'Female','female':'Female'})
    x['arrival_mode'] = x.arrival_mode.astype(str).str.strip().str.lower().map({k:v for v,ks in [('Walk-in',['walk-in','walk-n','wlk-in','walkin','wak-in']),('Ambulance',['ambulance','amblance']),('Referral',['referral'])] for k in ks})
    return x
