# użycie: setlay.py <katalog paczki> <repo> ; tworzy assets/hero/h_p_<sx>_<cl>_<pose>_<set>.webp
import sys,glob,re,os,numpy as np,cv2
from PIL import Image
from scipy import ndimage
SRC,REPO=sys.argv[1],sys.argv[2];OUT=sys.argv[3] if len(sys.argv)>3 else REPO+'/assets/hero'
SETN=['tytan','lowca','arcymag','krew','cien','smok','swit','zywioly'];FR={0:1,1:2,2:3,3:4,4:5,5:6} # komórka->klatka
def key(c):
    c=c.astype(np.float32)/255;a=np.clip(1-(np.minimum(c[...,0],c[...,2])-c[...,1]),0,1);a=np.clip((a-.08)/.85,0,1)
    M=np.array([1,0,1],np.float32);f=np.clip((c-(1-a[...,None])*M)/np.maximum(a[...,None],1e-3),0,1);return f,a
def gray(f,a,bg=.5):return cv2.cvtColor(((f*a[...,None]+bg*(1-a[...,None]))*255).astype(np.uint8),cv2.COLOR_RGB2GRAY).astype(np.float32)/255
def ecc(t,s,mode,W=None):
    W=np.eye(2,3,dtype=np.float32) if W is None else W.astype(np.float32)
    try:_,W=cv2.findTransformECC(t,s,W,mode,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,300,1e-6),None,5)
    except cv2.error:pass
    return W
def bbox(a):ys,xs=np.where(a>.5);return xs.min(),ys.min(),xs.max(),ys.max()
done=[]
for f in sorted(glob.glob(SRC+'/**/arkusz_sloty_*.png',recursive=True)):
    m=re.match(r'arkusz_sloty_([mf])_([a-z]+)_(.+)_('+'|'.join(SETN)+r')_p\d+\.png',os.path.basename(f))
    if not m:continue
    sx,cl,pose,st=m.groups();k=f'{sx}_{cl}_{pose}'
    base=np.asarray(Image.open(f'{REPO}/assets/hero/h_p_{k}.webp').convert('RGBA')).astype(np.float32)/255
    B=base[:,0:480];Ba=B[...,3]
    sh=np.asarray(Image.open(f).convert('RGB'));H,W=sh.shape[:2];ch,cw=H//2,W//3
    cells=[cv2.resize(sh[(i//3)*ch:(i//3+1)*ch,(i%3)*cw:(i%3+1)*cw],(480,600),interpolation=cv2.INTER_AREA) for i in range(6)]
    K=[key(c) for c in cells]
    # wyrównanie komórek względem siebie (przesunięcie)
    def wa(q,M):return (cv2.warpAffine(q[0],M,(480,600),flags=cv2.INTER_LINEAR),cv2.warpAffine(q[1],M,(480,600),flags=cv2.INTER_LINEAR))
    ref=K[0][1];rx0,ry0,rx1,ry1=bbox(ref)
    for i in range(1,6):
        x0_,y0_,x1_,y1_=bbox(K[i][1]);sc=(ry1-ry0)/max(1,(y1_-y0_))
        if abs(sc-1)>.15:sc=1
        M0=np.float32([[sc,0,(rx0+rx1)/2-sc*(x0_+x1_)/2],[0,sc,ry1-sc*y1_]]);K[i]=wa(K[i],M0)
    for i in range(1,6):
        Wt=ecc(gray(*K[0]),gray(*K[i]),cv2.MOTION_TRANSLATION)
        if np.abs(Wt[:,2]).max()<60:K[i]=(cv2.warpAffine(K[i][0],Wt,(480,600),flags=cv2.INTER_LINEAR+cv2.WARP_INVERSE_MAP),cv2.warpAffine(K[i][1],Wt,(480,600),flags=cv2.INTER_LINEAR+cv2.WARP_INVERSE_MAP))
    for it in range(2):
        for i in range(6):
            o=np.median(np.stack([K[j][0]*K[j][1][...,None] for j in range(6) if j!=i]),0);oa=np.median(np.stack([K[j][1] for j in range(6) if j!=i]),0)
            Wm=ecc(gray(o,oa),gray(*K[i]),cv2.MOTION_AFFINE)
            if np.abs(Wm[:,:2]-np.eye(2)).max()<.08 and np.abs(Wm[:,2]).max()<40:
                K[i]=(cv2.warpAffine(K[i][0],Wm,(480,600),flags=cv2.INTER_LINEAR+cv2.WARP_INVERSE_MAP),cv2.warpAffine(K[i][1],Wm,(480,600),flags=cv2.INTER_LINEAR+cv2.WARP_INVERSE_MAP))
    Mf=np.median(np.stack([q[0]*q[1][...,None] for q in K]),0);Ma=np.median(np.stack([q[1] for q in K]),0);Mf=Mf/np.maximum(Ma[...,None],1e-3)
    # rejestracja do bazy: bbox -> afiniczne ECC
    x0,y0,x1,y1=bbox(Ba);u0,v0,u1,v1=bbox(Ma);s=(y1-y0)/(v1-v0)
    T=np.array([[s,0,x0+(x1-x0)/2-s*(u0+(u1-u0)/2)],[0,s,y1-s*v1]],np.float32)
    Mw=lambda img:cv2.warpAffine(img,T,(480,600),flags=cv2.INTER_LINEAR)
    G1=gray(B[...,:3],Ba);G2=gray(Mw(Mf),Mw(Ma))
    D=ecc(G1,G2,cv2.MOTION_AFFINE)
    if np.abs(D[:,:2]-np.eye(2)).max()<.12 and np.abs(D[:,2]).max()<30:
        T=(np.vstack([D,[0,0,1]])@np.vstack([T,[0,0,1]]))[:2] if False else T
        A=np.vstack([T,[0,0,1]]);Di=cv2.invertAffineTransform(D);T=(np.vstack([Di,[0,0,1]])@A)[:2].astype(np.float32)
    Mw=lambda img:cv2.warpAffine(img,T,(480,600),flags=cv2.INTER_LINEAR)
    iou=((Mw(Ma)>.5)&(Ba>.5)).sum()/((Mw(Ma)>.5)|(Ba>.5)).sum()
    frames=[B]
    for i in range(6):
        cf,ca=K[i];d=np.sqrt(((cf-Mf)**2).sum(-1))*np.minimum(ca,1)
        new=(ca>.5)&(Ma<.5)
        m=((d>.16)&(ca>.5))|new
        hsv=cv2.cvtColor((cf*255).astype(np.uint8),cv2.COLOR_RGB2HSV);hm=cv2.cvtColor((np.clip(Mf,0,1)*255).astype(np.uint8),cv2.COLOR_RGB2HSV)
        skc=lambda h:(((h[...,0]<=16)|(h[...,0]>=170))&(h[...,1]>30)&(h[...,1]<140)&(h[...,2]>140))
        msk=cv2.dilate((skc(hm)&(Ma>.5)).astype(np.uint8),np.ones((15,15),np.uint8))>0
        skm=(skc(hm)&(Ma>.5));sc_=np.median(Mf[skm],0) if skm.sum()>50 else np.array([1,.8,.7])
        m&=~(skc(hsv)&msk&(np.sqrt(((cf-sc_)**2).sum(-1))<.10))
        zone=base[:,(i+1)*480:(i+2)*480,3]>.1  # strefa domyślnej warstwy w układzie bazy
        Ti=cv2.invertAffineTransform(T);zone=cv2.warpAffine(zone.astype(np.uint8),Ti,(480,600))>0
        zone=cv2.dilate(zone.astype(np.uint8),np.ones((61,61),np.uint8))>0
        if i==2:
            ys=np.where(zone.any(1))[0]
            if len(ys):zone=np.zeros_like(zone);zone[max(0,ys.min()):, :]=True
        m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8));m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8)).astype(bool)&zone
        lab,n=ndimage.label(m)
        if n:
            sz=ndimage.sum(np.ones_like(m),lab,range(1,n+1));mx=sz.max();m=np.isin(lab,[j+1 for j,v in enumerate(sz) if v>max(150,mx*.04)])
        hl=ndimage.binary_fill_holes(m)&~m;lh,nh=ndimage.label(hl)
        if nh:
            hs=ndimage.sum(np.ones_like(hl),lh,range(1,nh+1));m=m|np.isin(lh,[j+1 for j,v in enumerate(hs) if v<350])
        m&=(ca>.3)
        a=cv2.GaussianBlur(m.astype(np.float32),(3,3),0)*ca
        if st=='arcymag' and i==4:a=np.where(m,1.0,a)
        lay=np.dstack([cf,a]);lay=cv2.warpAffine(lay,T,(480,600),flags=cv2.INTER_LINEAR)
        frames.append(lay)
    outim=np.concatenate(frames,1);Image.fromarray((np.clip(outim,0,1)*255).astype(np.uint8),'RGBA').save(f'{OUT}/h_p_{k}_{st}.webp',quality=86,method=6)
    done.append((k,st));print(k,st,'iou',round(float(iou),3),flush=True)
