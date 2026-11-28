import sys,json
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix, ConfusionMatrixDisplay, precision_score, recall_score
from model import *

def run(path):
    raw = pd.read_csv(path)
    df = raw.drop_duplicates().copy()
    # Exclude conflicting repeated IDs rather than choose an arbitrary record.
    df = df[~df.patient_id.duplicated(keep=False)].copy()
    df['date'] = pd.to_datetime(df.arrival_time,format='mixed',dayfirst=True,errors='coerce')
    los = pd.to_numeric(df.length_of_stay_days,errors='coerce')
    df = df[df.date.notna() & los.gt(0)].sort_values('date')
    x = clean_features(df)
    y = (df.length_of_stay_days <= 1).astype(int)
    n = len(df); a=int(n*.6); b=int(n*.8)
    pre = ColumnTransformer([('num',Pipeline([('fill',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUM),('cat',Pipeline([('fill',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),CAT)])
    results={}; candidates={}
    for name,est in [('Logistic regression',LogisticRegression(max_iter=1000)),('Random forest',RandomForestClassifier(n_estimators=200,min_samples_leaf=10,random_state=42,n_jobs=-1))]:
        pipe=Pipeline([('pre',pre),('model',est)])
        pipe.fit(x.iloc[:a],y.iloc[:a]); p=pipe.predict_proba(x.iloc[a:b])[:,1]
        results[name]={'validation_average_precision':average_precision_score(y.iloc[a:b],p)}; candidates[name]=pipe
    best=max(results,key=lambda k:results[k]['validation_average_precision']); pipe=candidates[best]
    p=pipe.predict_proba(x.iloc[b:])[:,1]; actual=y.iloc[b:]; pred=p>=.5
    report={'raw_rows':len(raw),'exact_duplicates':int(raw.duplicated().sum()),'conflicting_id_rows_removed':int(len(raw.drop_duplicates())-len(raw.drop_duplicates()[~raw.drop_duplicates().patient_id.duplicated(keep=False)])),'usable_rows':n,'positive_rows':int(y.sum()),'split_sizes':[a,b-a,n-b],'cleaned_missing':x.isna().sum().to_dict(),'models':results,'selected':best,'test_prevalence':float(actual.mean()),'test_roc_auc':roc_auc_score(actual,p),'test_average_precision':average_precision_score(actual,p),'test_brier':brier_score_loss(actual,p),'baseline_brier':brier_score_loss(actual,[y.iloc[:a].mean()]*len(actual)),'test_precision_at_0.5':precision_score(actual,pred,zero_division=0),'test_recall_at_0.5':recall_score(actual,pred,zero_division=0),'confusion_matrix':confusion_matrix(actual,pred).tolist()}
    joblib.dump(pipe,'model.joblib'); open('metrics.json','w').write(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
    ConfusionMatrixDisplay.from_predictions(actual,pred); plt.tight_layout(); plt.savefig('confusion_matrix.png'); plt.close()
    y.value_counts().sort_index().rename(index={0:'Over 24 hours',1:'Within 24 hours'}).plot.bar(rot=0); plt.ylabel('Records'); plt.tight_layout(); plt.savefig('length_of_stay.png'); plt.close()
    x.iloc[b:b+20].to_csv('demo_patients.csv',index=False) if False else None
if __name__=='__main__': run(sys.argv[1] if len(sys.argv)>1 else 'train.csv')
