import csv,json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1]; O=R/'results'/'evaluation'; rows=list(csv.DictReader((O/'per_image_metrics.csv').open(encoding='utf-8'))); conditions=['pixel_25','rectangle_25','stripe_25','rectangle_10','rectangle_40']; methods=['Nearest Fill','Random-DDPM','MixMask-DDPM']; summary=[]
for c in conditions:
 for m in methods:
  rr=[r for r in rows if r['condition']==c and r['method']==m]; tp=sum(int(r['tp']) for r in rr); fp=sum(int(r['fp']) for r in rr); fn=sum(int(r['fn']) for r in rr); b=[float(r['boundary_f1']) for r in rr if r['boundary_f1'] not in ('', 'None')]; summary.append({'condition':c,'method':m,'n':len(rr),'tp':tp,'fp':fp,'fn':fn,'iou':tp/(tp+fp+fn),'f1':2*tp/(2*tp+fp+fn),'boundary_f1':float(np.mean(b)) if b else '', 'known_retention_min':min(float(r['known_retention']) for r in rr)})
with (O/'summary.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
main=[]
for m in methods:
 v=[r['iou'] for r in summary if r['method']==m and r['condition'] in conditions[:3]]; main.append({'method':m,'pixel_25':v[0],'rectangle_25':v[1],'stripe_25':v[2],'mean_iou':float(np.mean(v))})
with (O/'main_table.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=list(main[0])); w.writeheader(); w.writerows(main)
import matplotlib.pyplot as plt
plt.figure(figsize=(6,4))
for m in methods:
 ys=[next(r['iou'] for r in summary if r['method']==m and r['condition']==f'rectangle_{q}') for q in (10,25,40)]; plt.plot([.1,.25,.4],ys,'o-',label=m)
plt.xlabel('Rectangle missing ratio'); plt.ylabel('Unknown-region IoU'); plt.legend(); plt.tight_layout(); plt.savefig(O/'rectangle_iou_curve.png',dpi=180); plt.close()
report={'n_test':200,'expected_records':3000,'actual_records':len(rows),'methods':methods,'conditions':conditions,'metric_scope':'unknown pixels only','known_retention_min':min(float(r['known_retention']) for r in rows)}
(O/'evaluation_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps({'report':report,'main':main},indent=2))
