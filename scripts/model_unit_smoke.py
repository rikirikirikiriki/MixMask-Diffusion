import sys, torch, json, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.diffusion_model import ConditionalUNet, make_schedulers, masked_noise_loss, inpaint_ddim
ROOT=Path(__file__).resolve().parents[1]; device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); torch.manual_seed(42)
model=ConditionalUNet().to(device); sch,_=make_schedulers(); x0=torch.randint(0,2,(2,1,64,64),device=device).float()*2-1; mask=torch.ones_like(x0); mask[:,:,:16,:]=0; t=torch.tensor([10,100],device=device); noise=torch.randn_like(x0); loss=masked_noise_loss(model,x0,mask,t,noise,sch); loss.backward(); known=x0*mask; pred=inpaint_ddim(model,known,mask,seed=42,steps=30)
report={'device':str(device),'parameters':sum(p.numel() for p in model.parameters()),'forward_loss':float(loss.detach().cpu()),'output_shape':list(pred.shape),'known_preservation':float((pred[mask.bool()]==known[mask.bool()]).float().mean().cpu())}
(ROOT/'results'/'model_unit_smoke.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2))
