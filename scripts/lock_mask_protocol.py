from pathlib import Path
import json,hashlib,numpy as np,sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT)); from src.masks import make_mask,nearest_fill
OUT=ROOT/'data'/'processed'/'WHU_64'; RES=ROOT/'results'; N=200; seed=42
conditions=[('pixel_25','pixel',.25),('rectangle_25','rectangle',.25),('stripe_25','stripe',.25),('rectangle_10','rectangle',.10),('rectangle_40','rectangle',.40)]
masks={}; report={'seed':seed,'n_test':N,'conditions':[],'nearest_fill_known_preservation':True}
for ci,(name,kind,ratio) in enumerate(conditions):
 batch=np.stack([make_mask(kind,ratio,seed+ci*10000+i) for i in range(N)]); masks[name]=batch; actual=1-batch.mean(axis=(1,2)); report['conditions'].append({'name':name,'kind':kind,'target_ratio':ratio,'mean_actual_ratio':float(actual.mean()),'min_actual_ratio':float(actual.min()),'max_actual_ratio':float(actual.max()),'empty_masks':int((batch.sum((1,2))==0).sum())})
np.savez_compressed(OUT/'locked_test_masks.npz',**masks)
sample=np.arange(64*64,dtype=np.int32).reshape(64,64); check=nearest_fill(sample,masks['pixel_25'][0]); assert np.array_equal(check[masks['pixel_25'][0].astype(bool)],sample[masks['pixel_25'][0].astype(bool)])
report['reproducible_single_seed']=bool(np.array_equal(make_mask('rectangle',.25,123),make_mask('rectangle',.25,123))); report['mask_file_sha256']=hashlib.sha256((OUT/'locked_test_masks.npz').read_bytes()).hexdigest(); (RES/'mask_protocol.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); (RES/'mask_protocol.md').write_text('# Locked mask protocol\n\n'+json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2))
