from __future__ import annotations
import math, torch
from torch import nn
from diffusers import DDPMScheduler, DDIMScheduler

class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, time_dim):
        super().__init__(); self.norm1=nn.GroupNorm(8,c_in); self.conv1=nn.Conv2d(c_in,c_out,3,padding=1); self.time=nn.Linear(time_dim,c_out); self.norm2=nn.GroupNorm(8,c_out); self.conv2=nn.Conv2d(c_out,c_out,3,padding=1); self.skip=nn.Conv2d(c_in,c_out,1) if c_in!=c_out else nn.Identity()
    def forward(self,x,t):
        h=self.conv1(torch.nn.functional.silu(self.norm1(x))); h=h+self.time(t)[:,:,None,None]; h=self.conv2(torch.nn.functional.silu(self.norm2(h))); return h+self.skip(x)

class ConditionalUNet(nn.Module):
    def __init__(self, base=32, time_dim=128):
        super().__init__(); self.time_dim=time_dim; self.t1=nn.Linear(time_dim,time_dim); self.t2=nn.Linear(time_dim,time_dim)
        self.inp=nn.Conv2d(3,base,3,padding=1); self.r1=ResBlock(base,base,time_dim); self.down1=nn.Conv2d(base,64,4,2,1); self.r2=ResBlock(64,64,time_dim); self.down2=nn.Conv2d(64,128,4,2,1); self.r3=ResBlock(128,128,time_dim); self.mid=ResBlock(128,128,time_dim)
        self.up2=nn.ConvTranspose2d(128,64,4,2,1); self.u2=ResBlock(128,64,time_dim); self.up1=nn.ConvTranspose2d(64,base,4,2,1); self.u1=ResBlock(base*2,base,time_dim); self.out=nn.Conv2d(base,1,3,padding=1)
    def time_embed(self,t):
        t=t.float().reshape(-1,1)/200.0; half=self.time_dim//2; freqs=torch.exp(-math.log(10000)*torch.arange(half,device=t.device)/(half-1)); e=torch.cat([torch.sin(t*freqs),torch.cos(t*freqs)],1); return self.t2(torch.nn.functional.silu(self.t1(e)))
    def forward(self,x,t):
        te=self.time_embed(t); h0=self.inp(x); h1=self.r1(h0,te); h2=self.r2(self.down1(h1),te); h3=self.r3(self.down2(h2),te); h=self.mid(h3,te); h=self.up2(h); h=self.u2(torch.cat([h,h2],1),te); h=self.up1(h); h=self.u1(torch.cat([h,h1],1),te); return self.out(h)

def make_schedulers():
    train=DDPMScheduler(num_train_timesteps=200,beta_schedule='squaredcos_cap_v2',prediction_type='epsilon',clip_sample=False); ddim=DDIMScheduler(num_train_timesteps=200,beta_schedule='squaredcos_cap_v2',prediction_type='epsilon',clip_sample=False); return train,ddim

def masked_noise_loss(model,x0,mask,t,noise,scheduler):
    xt=scheduler.add_noise(x0,noise,t); known=x0*mask; pred=model(torch.cat([xt,known,mask],1),t); unknown=1-mask; per=((pred-noise)**2*unknown).sum((1,2,3))/(unknown.sum((1,2,3)).clamp_min(1)); return per.mean()

def inpaint_ddim(model,known_map,mask,seed=42,steps=30,eta=0.0):
    device=known_map.device; _,sched=make_schedulers(); sched.set_timesteps(steps,device=device); g=torch.Generator(device=device).manual_seed(seed); x=torch.randn(known_map.shape,generator=g,device=device); known_noise=torch.randn(known_map.shape,generator=g,device=device)
    for i,t in enumerate(sched.timesteps):
        ti=t.expand(known_map.shape[0]); ab=sched.alphas_cumprod[t].to(device); noisy_known=ab.sqrt()*known_map+(1-ab).sqrt()*known_noise; x=noisy_known*mask+x*(1-mask); pred=model(torch.cat([x,known_map*mask,mask],1),ti); x=sched.step(pred,t,x,eta=eta).prev_sample
    return (x* (1-mask) + known_map*mask).clamp(-1,1)

