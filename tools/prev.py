import sys
from PIL import Image
d,key,out=sys.argv[1],sys.argv[2],sys.argv[3];S=['tytan','lowca','arcymag','krew','cien','smok','swit','zywioly']
W=Image.new('RGBA',(240*8,300),(60,70,60,255))
for i,st in enumerate(S):
    im=Image.open(f'{d}/h_p_{key}_{st}.webp').convert('RGBA');fr=lambda k:im.crop((k*480,0,k*480+480,600))
    c=fr(0).copy()
    for k in [5,6,3,4,2,1]:c=Image.alpha_composite(c,fr(k))
    W.alpha_composite(c.resize((240,300)),(i*240,0))
W.save(out)
