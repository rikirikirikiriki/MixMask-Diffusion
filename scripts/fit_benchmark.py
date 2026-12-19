import sys,time,json,torch,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1])); from src.diffusion_model import ConditionalUNet,make_schedulers,masked_noise_loss
from src.masks import make_mask
R=Path(__file__).resolve().parents[1]; device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); torch.manual_seed(42); np.random.seed(42)
paths=sorted((R/'data'/'processed'/'WHU_64'/'train').glob('*.npy'))[:8]; x0=torch.from_numpy(np.stack([np.load(p) for p in paths])).float().unsqueeze(1)*2-1; mask=torch.from_numpy(np.stack([make_mask('rectangle',.25,42+i) for i in range(8)])).float().unsqueeze(1); x0=x0.to(device); mask=mask.to(device)
model=ConditionalUNet().to(device); opt=torch.optim.AdamW(model.parameters(),lr=2e-4); sch,_=make_schedulers(); losses=[]
for step in range(20):
 t=torch.randint(0,200,(8,),device=device); noise=torch.randn_like(x0); opt.zero_grad(set_to_none=True); loss=masked_noise_loss(model,x0,mask,t,noise,sch); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
if device.type=='cuda': torch.cuda.reset_peak_memory_stats()
t0=time.perf_counter(); bench=[]
for step in range(100):
 t=torch.randint(0,200,(8,),device=device); noise=torch.randn_like(x0); opt.zero_grad(set_to_none=True); loss=masked_noise_loss(model,x0,mask,t,noise,sch); loss.backward(); opt.step(); bench.append(float(loss.detach().cpu()))
if device.type=='cuda': torch.cuda.synchronize()
report={'formal_data':True,'device':str(device),'parameters':sum(p.numel() for p in model.parameters()),'fit_steps':20,'fit_loss_first':losses[0],'fit_loss_last':losses[-1],'fit_loss_min':min(losses),'benchmark_steps':100,'benchmark_batch':8,'benchmark_seconds':time.perf_counter()-t0,'benchmark_loss_first':bench[0],'benchmark_loss_last':bench[-1],'peak_memory_allocated_bytes':torch.cuda.max_memory_allocated() if device.type=='cuda' else 0,'peak_memory_reserved_bytes':torch.cuda.max_memory_reserved() if device.type=='cuda' else 0,'estimated_40_epoch_hours_rough':None}
(R/'results'/'model_fit_benchmark.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2))
