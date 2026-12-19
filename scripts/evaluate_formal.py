from __future__ import annotations
import sys,csv,json,time
from pathlib import Path
import numpy as np, torch
from PIL import Image,ImageDraw
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1])); from src.diffusion_model import ConditionalUNet,inpaint_ddim; from src.masks import nearest_fill
R=Path(__file__).resolve().parents[1]; DATA=R/'data'/'processed'/'WHU_64'; OUT=R/'results'/'evaluation'; OUT.mkdir(parents=True,exist_ok=True); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
files=sorted((DATA/'test').glob('[0-9]*.npy')); x=np.stack([np.load(p) for p in files]).astype('uint8'); masks_np=dict(np.load(DATA/'locked_test_masks.npz')); names=['pixel_25','rectangle_25','stripe_25','rectangle_10','rectangle_40']; models={}
for name in ['Random-DDPM','MixMask-DDPM']:
 m=ConditionalUNet().to(device); c=torch.load(R/'results'/'training'/f'{name}_best.pt',map_location=device); m.load_state_dict(c['model']); m.eval(); models[name]=m

def metrics(pred,true,mask):
 u=(1-mask).astype(bool); p=pred.astype(bool); y=true.astype(bool); tp=int((p&y&u).sum()); fp=int((p&~y&u).sum()); fn=int((~p&y&u).sum()); iou=tp/(tp+fp+fn) if tp+fp+fn else None; f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
 from scipy.ndimage import binary_erosion,binary_dilation
 pb=(p^binary_erosion(p)); yb=(y^binary_erosion(y)); pu=pb&u; yu=yb&u; pm=binary_dilation(pu,iterations=1)&yu; ym=binary_dilation(yu,iterations=1)&pu; bprec=pm.sum()/pu.sum() if pu.sum() else None; brec=ym.sum()/yu.sum() if yu.sum() else None; bf=2*bprec*brec/(bprec+brec) if bprec is not None and brec is not None and bprec+brec else None
 return tp,fp,fn,iou,f1,bf,float(np.mean(pred[mask.astype(bool)]==true[mask.astype(bool)]))
rows=[]; chunk=25; start=time.perf_counter()
for ci,cond in enumerate(names):
 masks_c=masks_np[cond]
 for st in range(0,len(x),chunk):
  en=min(st+chunk,len(x)); true=x[st:en]; m=masks_c[st:en]; true_t=torch.from_numpy(true).float().unsqueeze(1).to(device)*2-1; mask_t=torch.from_numpy(m).float().unsqueeze(1).to(device)
  preds={'Nearest Fill':np.stack([nearest_fill(true[i],m[i]) for i in range(en-st)])}
  with torch.no_grad():
   for mn,model in models.items(): preds[mn]=((inpaint_ddim(model,true_t*mask_t,mask_t,seed=100000+st+ci*1000,steps=30).squeeze(1).cpu().numpy()>0).astype('uint8'))
  for i in range(en-st):
   for mn,pred in preds.items():
    tp,fp,fn,iou,f1,bf,keep=metrics(pred[i],true[i],m[i]); rows.append({'sample_index':st+i,'condition':cond,'method':mn,'tp':tp,'fp':fp,'fn':fn,'iou':iou,'f1':f1,'boundary_f1':bf,'known_retention':keep})
print(f'evaluation seconds={time.perf_counter()-start:.2f}')
fields=list(rows[0]);
with (OUT/'per_image_metrics.csv').open('w',newline='',encoding='utf-8') as f: w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
summary=[]
for cond in names:
 for mn in ['Nearest Fill','Random-DDPM','MixMask-DDPM']:
  rr=[r for r in rows if r['condition']==cond and r['method']==mn]; summary.append({'condition':cond,'method':mn,'n':len(rr),'tp':sum(r['tp'] for r in rr),'fp':sum(r['fp'] for r in rr),'fn':sum(r['fn'] for r in rr),'iou':(sum(r['tp'] for r in rr)/(sum(r['tp'] for r in rr)+sum(r['fp'] for r in rr)+sum(r['fn'] for r in rr))), 'f1':(2*sum(r['tp'] for r in rr)/(2*sum(r['tp'] for r in rr)+sum(r['fp'] for r in rr)+sum(r['fn'] for r in rr))), 'boundary_f1':float(np.nanmean([r['boundary_f1'] for r in rr if r['boundary_f1'] is not None])) if any(r['boundary_f1'] is not None for r in rr) else None,'known_retention_min':min(r['known_retention'] for r in rr)})
with (OUT/'summary.csv').open('w',newline='',encoding='utf-8') as f: w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
main=[]
for mn in ['Nearest Fill','Random-DDPM','MixMask-DDPM']:
 vals=[r['iou'] for r in summary if r['method']==mn and r['condition'] in ['pixel_25','rectangle_25','stripe_25']]; main.append({'method':mn,'pixel_25':vals[0],'rectangle_25':vals[1],'stripe_25':vals[2],'mean_iou':float(np.mean(vals))})
with (OUT/'main_table.csv').open('w',newline='',encoding='utf-8') as f: w=csv.DictWriter(f,fieldnames=list(main[0])); w.writeheader(); w.writerows(main)
# plots
plt.figure(figsize=(6,4)); ratios=[.1,.25,.4]
for mn in ['Nearest Fill','Random-DDPM','MixMask-DDPM']:
 ys=[next(r['iou'] for r in summary if r['method']==mn and r['condition']==f'rectangle_{int(q*100)}') for q in ratios]; plt.plot(ratios,ys,'o-',label=mn)
plt.xlabel('Rectangle missing ratio'); plt.ylabel('Unknown-region IoU'); plt.legend(); plt.tight_layout(); plt.savefig(OUT/'rectangle_iou_curve.png',dpi=180); plt.close()
# fixed comparison contact sheet
idx=0; cond='rectangle_25'; m=masks_np[cond][idx]; gt=x[idx]; ims=[gt,gt*m]
for mn in ['Nearest Fill','Random-DDPM','MixMask-DDPM']:
 if mn=='Nearest Fill': ims.append(nearest_fill(gt,m))
 else:
  t=torch.from_numpy(gt[None,None].astype('float32')*2-1).to(device); mt=torch.from_numpy(m[None,None].astype('float32')).to(device); ims.append(((inpaint_ddim(models[mn],t*mt,mt,seed=100000,steps=30).squeeze().cpu().numpy()>0).astype('uint8')))
canvas=Image.new('RGB',(5*140,180),'white'); d=ImageDraw.Draw(canvas)
for i,(im,label) in enumerate(zip(ims,['GT','Missing input','Nearest Fill','Random-DDPM','MixMask-DDPM'])): pic=Image.fromarray((im*255).astype('uint8')).resize((128,128),Image.Resampling.NEAREST).convert('RGB'); canvas.paste(pic,(i*140+6,6)); d.text((i*140+6,140),label,fill='black')
canvas.save(OUT/'comparison_rectangle25_sample0.png')
report={'n_test':len(x),'expected_records':len(x)*len(names)*3,'actual_records':len(rows),'methods':['Nearest Fill','Random-DDPM','MixMask-DDPM'],'conditions':names,'model_checkpoint_hashes':{n:__import__('hashlib').sha256((R/'results'/'training'/f'{n}_best.pt').read_bytes()).hexdigest() for n in models},'metric_scope':'unknown pixels only','known_retention_min':min(r['known_retention'] for r in rows)}
(OUT/'evaluation_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2)); print('MAIN',json.dumps(main,indent=2))

