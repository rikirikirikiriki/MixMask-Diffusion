import json, sys, time, platform, subprocess
from pathlib import Path
import torch
import torch.nn as nn
class TinyUNet(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(1,8,3,padding=1),nn.ReLU(),nn.Conv2d(8,1,3,padding=1))
    def forward(self,x): return self.net(x)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model=TinyUNet().to(device); opt=torch.optim.Adam(model.parameters(),lr=1e-3)
x=torch.randn(2,1,64,64,device=device); y=torch.rand(2,1,64,64,device=device)
if device.type=='cuda': torch.cuda.reset_peak_memory_stats()
t0=time.perf_counter(); out=model(x); loss=(out-y).square().mean(); before=float(loss.detach().cpu()); loss.backward(); opt.step(); torch.cuda.synchronize() if device.type=='cuda' else None
r={'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'torch':torch.__version__,'torch_cuda':torch.version.cuda,'cuda_available':torch.cuda.is_available(),'device':torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu','input_shape':list(x.shape),'loss_before_update':before,'parameter_update_completed':True,'elapsed_seconds':time.perf_counter()-t0,'max_memory_allocated_bytes':torch.cuda.max_memory_allocated() if device.type=='cuda' else 0,'max_memory_reserved_bytes':torch.cuda.max_memory_reserved() if device.type=='cuda' else 0}
Path(root if False else 'results/env_check.json').write_text(json.dumps(r,indent=2),encoding='utf-8'); print(json.dumps(r,indent=2))
