import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
rng=np.random.default_rng(2026)
import os; BASE=os.path.dirname(os.path.abspath(__file__)); SRC=os.path.join(BASE,'..','construction_projects_github.csv')
orig=pd.read_csv(SRC); orig['ov']=orig.budget_variance/orig.project_budget; orig['lb']=np.log(orig.project_budget)
FEAT=['material_delay_days','weather_delay_days','safety_incidents','project_duration_days','worker_count','equipment_utilization','completion_percentage','lb']
dm=LinearRegression().fit(orig[FEAT],orig.delay_days); RES=(orig.delay_days-dm.predict(orig[FEAT])).values
OVF=['delay_days','material_delay_days','safety_incidents','equipment_utilization','completion_percentage','lb','project_duration_days']
om=LinearRegression().fit(orig[OVF],orig.ov); ORES=(orig.ov-om.predict(orig[OVF])).values
wl=LinearRegression().fit(orig[['lb']],np.log(orig.worker_count)); WRES=(np.log(orig.worker_count)-wl.predict(orig[['lb']])).values
COMP=orig.completion_percentage.values
orig['ld']=np.log(orig.project_duration_days)
wl2=LinearRegression().fit(orig[['lb','ld']],np.log(orig.worker_count)); WRES2=(np.log(orig.worker_count)-wl2.predict(orig[['lb','ld']])).values
from sklearn.linear_model import PoissonRegressor
sp=PoissonRegressor(alpha=0,max_iter=500).fit(orig[['project_duration_days']]/1000,orig.safety_incidents)

def draw_material(n):
    z=rng.random(n)<0.321; v=np.rint(np.exp(rng.normal(1.95,0.63,n))).clip(1,60); return np.where(z,v,0).astype(int)
def draw_weather(n):
    z=rng.random(n)<0.439; v=np.rint(np.exp(rng.normal(1.61,0.65,n))).clip(1,45); return np.where(z,v,0).astype(int)
def draw_workers(lb,dur,wide=False):
    X=pd.DataFrame({'lb':lb,'ld':np.log(dur)})
    w=np.exp(wl2.predict(X)+rng.choice(WRES2,len(lb))*(1.6 if wide else 1)+rng.normal(0,0.05,len(lb)))
    return np.rint(w).clip(5,250).astype(int)
def draw_comp(n): return (rng.choice(COMP,n)+rng.normal(0,2,n)).clip(0.5,99.5)
def base(n,wide=False):
    lb=rng.normal(16.31,0.85,n).clip(np.log(5e5),np.log(3e8))
    dur=np.rint(rng.uniform(75,1150,n)).astype(int)
    return dict(lb=lb,
      project_duration_days=dur,
      equipment_utilization=rng.normal(77,11.5,n).clip(30,100),
      completion_percentage=draw_comp(n),
      safety_incidents=rng.poisson(sp.predict(pd.DataFrame({'project_duration_days':dur/1000}))).clip(0,15),
      material_delay_days=draw_material(n), weather_delay_days=draw_weather(n),
      worker_count=draw_workers(lb,dur,wide))
def finish(d,force_delay=None):
    d=pd.DataFrame(d)
    if force_delay is None:
        pred=dm.predict(d[FEAT]); delay=np.rint(pred+rng.choice(RES,len(d))).clip(0,120).astype(int)
    else: delay=np.asarray(force_delay).astype(int)
    d['delay_days']=delay
    ov=(om.predict(d[OVF])+rng.choice(ORES,len(d))+rng.normal(0,0.01,len(d))).clip(-0.40,0.60)
    bud=np.exp(d.lb).round(2); act=(bud*(1+ov)).round(2)
    out=pd.DataFrame({'project_budget':bud,'actual_cost':act,'budget_variance':(act-bud).round(2),
      'worker_count':d.worker_count,'equipment_utilization':d.equipment_utilization.round(2),
      'safety_incidents':d.safety_incidents,'material_delay_days':d.material_delay_days,'weather_delay_days':d.weather_delay_days,
      'completion_percentage':d.completion_percentage.round(2),'project_duration_days':d.project_duration_days,'delay_days':delay})
    out['delay_risk']=np.where(delay<=7,'Low',np.where(delay<=20,'Medium','High'))
    return out

parts=[]
# A: budget coverage, log-uniform 0.5M-300M
n=2500; b=base(n,wide=True); b['lb']=rng.uniform(np.log(5e5),np.log(3e8),n); b['worker_count']=draw_workers(b['lb'],b['project_duration_days'],True); parts.append(finish(b))
# B: every delay_days value 0..90, 20 rows each (forced; drivers made consistent)
rows=[];fd=[]
for dval in range(0,91):
    n=20;b=base(n)
    if dval==0:
        b['material_delay_days']=np.zeros(n,int);b['weather_delay_days']=np.zeros(n,int);b['safety_incidents']=np.minimum(b['safety_incidents'],1)
    else:
        share=rng.dirichlet([2,2,1.2],n)
        m=np.rint(dval*share[:,0]*rng.uniform(0.6,1.0,n)).astype(int);w=np.rint(dval*share[:,1]*rng.uniform(0.6,1.0,n)).astype(int)
        b['material_delay_days']=m.clip(0,60);b['weather_delay_days']=w.clip(0,45)
        b['safety_incidents']=np.maximum(b['safety_incidents'],np.rint(dval*share[:,2]/1.9).astype(int)).clip(0,15)
    rows.append(pd.DataFrame(b));fd+= [dval]*n
parts.append(finish(pd.concat(rows,ignore_index=True),np.array(fd)))
# C: integer columns, every value present
def force(col,vals,k):
    out=[]
    for v in vals:
        b=base(k); b[col]=np.full(k,v,int); out.append(pd.DataFrame(b))
    return finish(pd.concat(out,ignore_index=True))
parts+= [force('safety_incidents',range(0,16),40),force('material_delay_days',range(0,61),15),force('weather_delay_days',range(0,46),15)]
# D: extremes of the remaining numeric ranges
n=1500;b=base(n,wide=True)
b['project_duration_days']=np.rint(np.exp(rng.uniform(np.log(60),np.log(1500),n))).astype(int)
b['equipment_utilization']=rng.uniform(15,100,n); b['equipment_utilization'][:150]=100.0; b['equipment_utilization'][150:250]=15.0
c=rng.uniform(0,100,n); c[:100]=0.0; c[100:200]=100.0; b['completion_percentage']=c
b['worker_count']=np.rint(np.exp(rng.uniform(np.log(5),np.log(250),n))).astype(int)
b['project_duration_days'][:60]=60; b['project_duration_days'][60:120]=1500
parts.append(finish(b))
extra=pd.concat(parts,ignore_index=True)
N=30000; nm=N-len(extra)
main=finish(base(nm))
df=pd.concat([main,extra],ignore_index=True).sample(frac=1,random_state=7).reset_index(drop=True)
cols=list(orig.columns[:12]); df=df[cols]
df.to_csv(os.path.join(BASE,'construction_projects_synthetic.csv'),index=False)
print(len(df),'rows; main',nm,'extra',len(extra))
