from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parents[1]; z=np.load(R/'data'/'processed'/'WHU_64'/'locked_test_masks.npz'); names=['pixel_25','rectangle_25','stripe_25']; c=Image.new('RGB',(450,180),'white'); d=ImageDraw.Draw(c)
for i,n in enumerate(names):
 im=Image.fromarray((1-z[n][0])*255).resize((128,128),Image.Resampling.NEAREST).convert('RGB'); c.paste(im,(i*150+10,10)); d.text((i*150+10,145),n,fill='black')
c.save(R/'paper'/'overleaf_project'/'figures'/'mask_examples.png')
