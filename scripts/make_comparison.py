import sys,torch,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1])); from src.diffusion_model import ConditionalUNet,inpaint_ddim; from src.masks import nearest_fill
R=Path(__file__).resolve().parents[1]; D=R/'data'/'processed'/'WHU_64'; O=R/'results'/'evaluation'; x=np.load(sorted((D/'test').glob('[0-9]*.npy'))[0]); m=dict(np.load(D/'locked_test_masks.npz'))['rectangle_25'][0]; ims=[x,x*m,nearest_fill(x,m)]; dev=torch.device('cuda')
for n in ['Random-DDPM','MixMask-DDPM']:
 model=ConditionalUNet().to(dev); model.load_state_dict(torch.load(R/'results'/'training'/f'{n}_best.pt',map_location=dev)['model']); model.eval(); t=torch.from_numpy(x[None,None].astype('float32')*2-1).to(dev); mt=torch.from_numpy(m[None,None].astype('float32')).to(dev)
 with torch.no_grad(): y=inpaint_ddim(model,t*mt,mt,seed=100000,steps=30).squeeze().cpu().numpy()
 ims.append((y>0).astype('uint8'))
canvas=Image.new('RGB',(700,180),'white'); d=ImageDraw.Draw(canvas)
for i,(a,l) in enumerate(zip(ims,['GT','Missing input','Nearest Fill','Random-DDPM','MixMask-DDPM'])):
 canvas.paste(Image.fromarray((a*255).astype('uint8')).resize((128,128),Image.Resampling.NEAREST).convert('RGB'),(i*140+6,6)); d.text((i*140+6,140),l,fill='black')
canvas.save(O/'comparison_rectangle25_sample0.png')
