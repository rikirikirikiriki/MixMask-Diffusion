from __future__ import annotations
import numpy as np
H=W=64
def random_pixel(rng, ratio):
 n=int(round(ratio*H*W)); m=np.ones((H,W),dtype=np.uint8); m.flat[rng.choice(H*W,size=n,replace=False)]=0; return m
def random_rectangle(rng, ratio):
 target=ratio*H*W; best=None
 for h in range(1,H+1):
  w=max(1,min(W,int(round(target/h)))); area=h*w
  if best is None or abs(area-target)<abs(best[0]-target): best=(area,h,w)
 _,h,w=best; y=int(rng.integers(0,H-h+1)); x=int(rng.integers(0,W-w+1)); m=np.ones((H,W),dtype=np.uint8); m[y:y+h,x:x+w]=0; return m
def random_stripe(rng, ratio):
 target=int(round(ratio*H*W)); horizontal=bool(rng.integers(0,2))
 if horizontal: height=max(1,min(H,int(round(target/W)))); width=W
 else: width=max(1,min(W,int(round(target/H)))); height=H
 y=int(rng.integers(0,H-height+1)); x=int(rng.integers(0,W-width+1)); m=np.ones((H,W),dtype=np.uint8); m[y:y+height,x:x+width]=0; return m
def make_mask(kind,ratio,seed): return {'pixel':random_pixel,'rectangle':random_rectangle,'stripe':random_stripe}[kind](np.random.default_rng(seed),ratio)
def nearest_fill(known_map,mask):
 from scipy.ndimage import distance_transform_edt
 known=mask.astype(bool)
 if not known.any(): raise ValueError('mask has no known pixels')
 _,indices=distance_transform_edt(~known,return_indices=True); out=np.asarray(known_map).copy(); out[~known]=out[tuple(indices[:,~known])]; return out
