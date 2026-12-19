from __future__ import annotations
import sys,json,time,hashlib,random
from pathlib import Path
import numpy as np, torch
from tqdm import tqdm
sys.path.insert(0,str(Path(__file__).resolve().parents[1])); from src.diffusion_model import ConditionalUNet,make_schedulers,masked_noise_loss,inpaint_ddim; from src.masks import make_mask
R=Path(__file__).resolve().parents[1]; DATA=R/'data'/'processed'/'WHU_64'; OUT=R/'results'/'training'; OUT.mkdir(parents=True,exist_ok=True)
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); SEED=42; EPOCHS=40; BATCH=16
train=np.stack([np.load(p) for p in sorted((DATA/'train').glob('[0-9]*.npy'))]).astype('float32')*2-1; val=np.stack([np.load(p) for p in sorted((DATA/'val').glob('[0-9]*.npy'))[:50]]).astype('float32')*2-1
val=torch.from_numpy(val).unsqueeze(1).to(DEVICE)
val_masks={k:torch.from_numpy(np.stack([make_mask(k,.25,50000+i) for i in range(len(val))])).float().unsqueeze(1).to(DEVICE) for k in ['pixel','rectangle','stripe']}

def batch_masks(kind, ids, rng):
 arr=[]
 for j in ids:
  ratio=float(rng.uniform(.1,.4)); typ=kind if kind!='mix' else ['pixel','rectangle','stripe'][int(rng.integers(0,3))]; arr.append(make_mask(typ,ratio,1000000+int(j)*1000+int(rng.integers(0,999))))
 return torch.from_numpy(np.stack(arr)).float().unsqueeze(1).to(DEVICE)
def iou_unknown(pred,target,mask):
 p=(pred>0).float(); y=(target>0).float(); u=(1-mask); inter=(p*y*u).sum(); union=((p+y-p*y)*u).sum(); return float((inter/union.clamp_min(1)).detach().cpu())
def validate(model,sch):
 model.eval(); scores=[]
 with torch.no_grad():
  for k,m in val_masks.items(): scores.append(iou_unknown(inpaint_ddim(model,val*m,m,seed=700+len(scores),steps=30),val,m))
 model.train(); return float(np.mean(scores)),dict(zip(val_masks.keys(),scores))
def train_one(name,kind):
 torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED); model=ConditionalUNet().to(DEVICE); model.load_state_dict(torch.load(R/'results'/'initial_model.pt',map_location=DEVICE)); opt=torch.optim.AdamW(model.parameters(),lr=2e-4); sch,_=make_schedulers(); rng=np.random.default_rng(SEED); logs=[]; best=-1; best_epoch=None; updates=0; start=time.perf_counter(); n=len(train)
 for epoch in range(1,EPOCHS+1):
  order=np.arange(n); rng.shuffle(order); losses=[]; bar=tqdm(range(0,n,BATCH),desc=f'{name} epoch {epoch}/{EPOCHS}',unit='batch',leave=False)
  for st in bar:
   ids=order[st:st+BATCH]; x=torch.from_numpy(train[ids]).unsqueeze(1).to(DEVICE); m=batch_masks(kind,ids,rng); t=torch.randint(0,200,(len(ids),),device=DEVICE); noise=torch.randn_like(x); opt.zero_grad(set_to_none=True); loss=masked_noise_loss(model,x,m,t,noise,sch); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu())); updates+=1; bar.set_postfix(loss=f'{losses[-1]:.3f}')
  bar.close(); rec={'model':name,'epoch':epoch,'train_loss':float(np.mean(losses)),'updates':updates,'elapsed_seconds':time.perf_counter()-start}
  if epoch%5==0 or epoch==1:
   score,parts=validate(model,sch); rec['val_iou_unknown_mean']=score; rec['val_iou_by_mask']=parts
   if score>best: best=score; best_epoch=epoch; torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'seed':SEED,'updates':updates},OUT/f'{name}_best.pt')
  torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'seed':SEED,'updates':updates},OUT/f'{name}_last.pt'); logs.append(rec); (OUT/f'{name}_progress.json').write_text(json.dumps(logs,indent=2),encoding='utf-8')
 summary={'model':name,'mask_policy':kind,'epochs':EPOCHS,'updates':updates,'best_epoch':best_epoch,'best_val_iou_unknown_mean':best,'elapsed_seconds':time.perf_counter()-start,'device':str(DEVICE),'batch_size':BATCH,'learning_rate':2e-4,'seed':SEED,'initial_weight_sha256':hashlib.sha256((R/'results'/'initial_model.pt').read_bytes()).hexdigest()}; (OUT/f'{name}_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); return summary
if __name__=='__main__':
 allsum=[]
 for name,kind in [('Random-DDPM','pixel'),('MixMask-DDPM','mix')]: allsum.append(train_one(name,kind)); print(json.dumps(allsum[-1],indent=2))
 (OUT/'training_summary.json').write_text(json.dumps(allsum,indent=2),encoding='utf-8')

