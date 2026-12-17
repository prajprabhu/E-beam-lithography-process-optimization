# Copied verbatim from code cell 24 of Challenge_statement/TwinLitho_Challenge.ipynb (the embedded string V2_SOURCE,
# "Embedded copy of twinlitho_workflows.py"), so scripts can import the TwinLitho v2.0 engine and
# write result / recipe JSON files in exactly the challenge's format. Do not edit: if the notebook
# engine changes, copy the string again. Only this comment block was added.
"""TwinLitho v2.0: synthetic, offline SEM/STEM lithography model."""
from dataclasses import dataclass, asdict, replace
import json, csv
from pathlib import Path
import numpy as np
from scipy.ndimage import convolve1d, distance_transform_edt, binary_erosion
N, PITCH, CAP = 80, .5, 4.
PRESETS = {'SEM PMMA/Si': (1.1,13,.18), 'SEM HSQ/Si':(.85,15,.22), 'STEM PMMA/Si':(.65,18,.09), 'STEM HSQ/Si':(.55,20,.11)}
@dataclass(frozen=True)
class Settings:
    mode: str='SEM'; material: str='PMMA/Si'; family: str='bowtie'; seed: int=2026
    dx: int=2; dy: int=-1; gain: float=1.; steps: int=35
    core: float=1.1; halo: float=13.; fraction: float=.18
    energy_keV: float=30.; probe_fwhm_nm: float=2.
    uniform_dose_uC_cm2: float=480.; threshold_uC_cm2: float=300.
    def __post_init__(self):
        if self.mode+' '+self.material not in PRESETS or self.family not in ('lines','dots','rings','bowtie'): raise ValueError('Unknown preset or geometry')
        ranges={'seed':(0,4294967295),'dx':(-79,79),'dy':(-79,79),'steps':(1,200),'gain':(.05,5),'core':(.1,20),'halo':(.1,100),'fraction':(0,1),'energy_keV':(1,300),'probe_fwhm_nm':(.05,30),'uniform_dose_uC_cm2':(0,1e6),'threshold_uC_cm2':(.01,1e6)}
        for k,(lo,hi) in ranges.items():
            v=getattr(self,k)
            if not np.isfinite(v) or not lo<=v<=hi or (k in ('seed','dx','dy','steps') and not isinstance(v,(int,np.integer))): raise ValueError('Invalid '+k)
    @property
    def effective_core(self): return float(np.hypot(self.core,self.probe_fwhm_nm/2.354820045))
    @classmethod
    def preset(cls,mode='SEM',material='PMMA/Si',**kw):
        c,h,f=PRESETS[mode+' '+material]; return replace(cls(mode=mode,material=material,core=c,halo=h,fraction=f,energy_keV=200 if mode=='STEM' else 30,probe_fwhm_nm=.15 if mode=='STEM' else 2),**kw)

def array(a,binary=False):
    a=np.asarray(a,dtype=float)
    if a.shape!=(N,N) or not np.isfinite(a).all() or (a<0).any() or (binary and not np.isin(a,[0,1]).all()): raise ValueError('Invalid 80 × 80 map')
    return a

def layout(family,seed):
    def rand():
        nonlocal seed
        seed=(1664525*seed+1013904223)&0xffffffff; return seed/4294967296
    ox,oy=4*rand()-2,4*rand()-2; w,p=1.3+2.9*rand(),6+4*rand()
    y,x=np.indices((N,N)); x=(x-39.5)*PITCH-ox; y=(y-39.5)*PITCH-oy
    gx=np.abs(x-p*np.floor(x/p+.5)); gy=np.abs(y-p*np.floor(y/p+.5)); u=np.abs(x)-w/2
    shapes={'lines':gx<w/2,'dots':np.hypot(gx,gy)<w/2,'rings':np.abs(np.hypot(gx,gy)-p*.28)<w/3,'bowtie':(u>0)&(u<13)&(np.abs(y)<.65*u)}
    return (shapes[family]&(np.abs(x)<15.6)&(np.abs(y)<15.6)).astype(float)

def kernel(sigma):
    r=int(np.ceil(4*sigma/PITCH)); k=np.exp(-.5*(np.arange(-r,r+1)*PITCH/sigma)**2); k/=k.sum(); u=min(r,N-1); return k[r-u:r+u+1]

def shift(a,dx,dy,gain=1):
    out=np.zeros_like(a); x0,x1=max(0,dx),min(N,N+dx); y0,y1=max(0,dy),min(N,N+dy)
    out[y0:y1,x0:x1]=a[y0-dy:y1-dy,x0-dx:x1-dx]*gain; return out

class Model:
    def __init__(self,s): self.s=s; self.k=kernel(s.effective_core); self.h=kernel(s.halo)
    def blur(self,a):
        def conv(k): return convolve1d(convolve1d(a,k,axis=1,mode='constant'),k,axis=0,mode='constant')
        return (1-self.s.fraction)*conv(self.k)+self.s.fraction*conv(self.h)
    def forward(self,dose): return shift(self.blur(array(dose)),self.s.dx,self.s.dy,self.s.gain)
    def uniform(self,target): return array(target,True)*min(CAP,self.s.uniform_dose_uC_cm2/self.s.threshold_uC_cm2)
    def inverse(self,target):
        target=array(target,True); d=self.uniform(target); s=self.s
        for _ in range(s.steps):
            g=self.blur(shift(self.forward(d)-1.4*target,-s.dx,-s.dy,s.gain)); d=np.clip(d-.95/s.gain**2*(g+.008),0,CAP)
        return d

def develop(exposure): return (exposure>=1).astype(float)
def score(mask,target,dose):
    a,b=array(mask,True).astype(bool),array(target,True).astype(bool); inter=(a&b).sum(); union=(a|b).sum()
    ea=a&~binary_erosion(a); eb=b&~binary_erosion(b)
    edge=float(PITCH*(distance_transform_edt(~eb)[ea].mean()+distance_transform_edt(~ea)[eb].mean())/2) if ea.any() and eb.any() else None
    return [float(inter/union) if union else 1.,float(2*inter/(union+inter)) if union else 1.,edge,float(np.mean(dose))]

@dataclass(frozen=True)
class Instrument:
    current: float=10.; tick: float=.01; min: float=.01; max: float=100.; settle: float=.1; order: str='serpentine'

def recipe(dose,s,c=Instrument()):
    d=array(dose); vals=[c.current,c.tick,c.min,c.max,c.settle]
    if (d>CAP+1e-9).any() or not np.isfinite(vals).all() or c.current<=0 or c.tick<=0 or c.min<0 or c.max<c.min or c.settle<0 or c.order not in ('raster','serpentine'): raise ValueError('Invalid instrument or dose')
    lo=max(1,int(np.ceil(c.min/c.tick-1e-10))); hi=int(np.floor(c.max/c.tick+1e-10))
    if hi<lo or hi>1e9: raise ValueError('No valid dwell tick')
    factor=.01*s.threshold_uC_cm2*PITCH**2/c.current
    delivered=np.zeros_like(d); commands=[]; skipped=clipped=0
    for y in range(N):
        for x in (range(N-1,-1,-1) if c.order=='serpentine' and y%2 else range(N)):
            ideal=d[y,x]*factor; k=min(hi,int(np.floor(CAP*factor/c.tick+1e-10)),int(np.floor(ideal/c.tick+.5)))
            if k<lo:
                skipped+=int(d[y,x]>0); continue
            clipped+=int(ideal>hi*c.tick); t=k*c.tick; delivered[y,x]=t/factor
            commands.append(dict(index=len(commands),x_nm=(x-39.5)*PITCH,y_nm=(y-39.5)*PITCH,row=y,col=x,dwell_us=t,blank_during_move=True))
    return dict(schema='TwinLitho.virtual-recipe.v1',virtual_only=True,coordinate_system='centered nm; positive y follows increasing matrix row',pitch_nm=PITCH,settings=settings_dict(s),instrument=asdict(c),commands=commands,estimated_us=sum(x['dwell_us'] for x in commands)+len(commands)*c.settle,delivered_dose=delivered.tolist(),rmse=float(np.sqrt(np.mean((d-delivered)**2))),skipped=skipped,clipped=clipped)

def settings_dict(s): return {**asdict(s),'effective_core_sigma_nm':s.effective_core}
def load_result(path):
    r=json.loads(Path(path).read_text()); raw=r['settings']; s=Settings(**{k:raw[k] for k in Settings.__dataclass_fields__})
    if r['pitch']!=PITCH: raise ValueError('Incompatible pitch')
    t=array(r['target'] if 'target' in r else r['maps'][0],True); d=array(r.get('planned_dose',r.get('optimized_dose',r.get('maps',[None]*3)[2])))
    if (d>CAP).any(): raise ValueError('Dose exceeds cap')
    return s,t,d

def run(workflow,s=Settings(),target=None,dose=None,instrument=Instrument()):
    m=Model(s); t=layout(s.family,s.seed) if target is None else array(target,True); u=m.uniform(t)
    if workflow not in ('inverse','forward','drive'): raise ValueError('Unknown workflow')
    d=m.inverse(t) if workflow=='inverse' else (u if dose is None else array(dose))
    if (d>CAP).any(): raise ValueError('Dose exceeds cap')
    planned=develop(m.forward(d)); r=recipe(d,s,instrument) if workflow=='drive' else None; delivered=np.array(r['delivered_dose']) if r else d; e=m.forward(delivered); mask=develop(e)
    names,values=(['Uniform','Physics inverse'],[score(develop(m.forward(u)),t,u),score(mask,t,d)]) if workflow=='inverse' else ((['Planned','Virtual execution'],[score(planned,t,d),score(mask,t,delivered)]) if r else (['Forward'],[score(mask,t,d)]))
    return dict(schema='TwinLitho.three-modes.v1',workflow=workflow,settings=settings_dict(s),pitch=PITCH,cap=CAP,target=t.tolist(),optimized_dose=d.tolist(),planned_dose=d.tolist(),delivered_dose=delivered.tolist(),exposure=e.tolist(),developed=mask.tolist(),score_names=names,scores=values,recipe=r)

def save_json(path,result): Path(path).write_text(json.dumps(result,allow_nan=False),encoding='utf-8')
def save_csv(path,r):
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['index','x_nm','y_nm','row','col','dwell_us','blank_during_move']); w.writeheader(); w.writerows(r['commands'])
