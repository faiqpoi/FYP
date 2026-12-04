import pandas as pd, numpy as np, joblib
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, mean_absolute_error, r2_score
import os; BASE=os.path.dirname(os.path.abspath(__file__))
syn=pd.read_csv(os.path.join(BASE,'..','synthetic_data','construction_projects_synthetic.csv'))
real=pd.read_csv(os.path.join(BASE,'..','construction_projects_github.csv'))
def feats(d):
    X=d.drop(columns=['delay_days','delay_risk']).copy()
    X['overrun_pct']=X.budget_variance/X.project_budget
    return X
LAB=['Low','Medium','High']
# --- classifier: delay_risk (delay_days excluded to avoid leakage)
Xs,ys=feats(syn),syn.delay_risk
Xtr,Xva,ytr,yva=train_test_split(Xs,ys,test_size=0.2,random_state=1,stratify=ys)
clf=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.06,random_state=1,class_weight='balanced').fit(Xtr,ytr)
for name,X,y in [('synthetic holdout',Xva,yva),('REAL original (5,000)',feats(real),real.delay_risk)]:
    p=clf.predict(X); print(f'\n[Risk classifier] {name}: acc={accuracy_score(y,p):.3f} macroF1={f1_score(y,p,average="macro"):.3f}')
    print(pd.DataFrame(confusion_matrix(y,p,labels=LAB),index=['true_'+l for l in LAB],columns=LAB).to_string())
# --- regressor: delay_days
rtr,rva,ytr2,yva2=train_test_split(Xs,syn.delay_days,test_size=0.2,random_state=1)
reg=HistGradientBoostingRegressor(max_iter=300,learning_rate=0.06,random_state=1).fit(rtr,ytr2)
for name,X,y in [('synthetic holdout',rva,yva2),('REAL original (5,000)',feats(real),real.delay_days)]:
    p=reg.predict(X); print(f'[Delay regressor] {name}: MAE={mean_absolute_error(y,p):.2f} days  R2={r2_score(y,p):.3f}')
# importance on real data via permutation
from sklearn.inspection import permutation_importance
r=permutation_importance(clf,feats(real),real.delay_risk,n_repeats=5,random_state=1,scoring='f1_macro')
print('\nTop drivers (permutation importance, real data):');print(pd.Series(r.importances_mean,index=feats(real).columns).sort_values(ascending=False).head(6).round(3).to_string())
joblib.dump(clf,os.path.join(BASE,'delay_risk_classifier.joblib')); joblib.dump(reg,os.path.join(BASE,'delay_days_regressor.joblib'))
