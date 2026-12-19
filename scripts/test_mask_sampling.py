from pathlib import Path
import json,sys,numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT)); from src.masks import make_mask,nearest_fill
rng=np.random.default_rng(42); report={'n':1000,'training_ratio_range':[0.1,0.4],'kinds':{},'tests':{}}
for kind in ['pixel','rectangle','stripe']:
 ratios=[]
 for i in range(1000): ratios.append(float(1-make_mask(kind,float(rng.uniform(.1,.4)),100000+i).mean()))
 report['kinds'][kind]={'mean':float(np.mean(ratios)),'min':float(np.min(ratios)),'max':float(np.max(ratios)),'empty':0}
a=np.arange(4096).reshape(64,64); m=make_mask('rectangle',.25,42); f=nearest_fill(a,m); report['tests']['known_pixels_unchanged']=bool(np.array_equal(f[m.astype(bool)],a[m.astype(bool)])); report['tests']['reproducible']=bool(np.array_equal(make_mask('pixel',.25,42),make_mask('pixel',.25,42))); (ROOT/'results'/'mask_sampling_test.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2))
