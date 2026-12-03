# użycie: setlay.py <katalog paczki> <repo> [katalog wyjścia]
# Arkusze arkusz_sloty_<sx>_<cl>_<poza>_<komplet>_pNN.png (3x2: hełm, naramienniki, klatka / rękawice, spodnie, buty),
# każda komórka to pełna postać z jedną częścią. Każdą komórkę dopasowuje się osobno do bazy h_p_<sx>_<cl>_<poza>.webp,
# mediana komórek = ciało bez części, różnica = część. Wynik: h_p_<...>_<komplet>.webp (7 klatek 480x600).
import sys,glob,re,os,numpy as np,cv2
from PIL import Image
from scipy import ndimage
SETN=['tytan','lowca','arcymag','krew','cien','smok','swit','zywioly']
def key(c):
    c=c.astype(np.float32)/255;a=np.clip(1-(np.minimum(c[...,0],c[...,2])-c[...,1]),0,1);a=np.clip((a-.08)/.85,0,1)
    M=np.array([1,0,1],np.float32);f=np.clip((c-(1-a[...,None])*M)/np.maximum(a[...,None],1e-3),0,1);return f,a
def gray(f,a,bg=.5):return cv2.cvtColor(((f*a[...,None]+bg*(1-a[...,None]))*255).astype(np.uint8),cv2.COLOR_RGB2GRAY).astype(np.float32)/255
def ecc(t,s,mode,W=None,it=300):
    W=np.eye(2,3,dtype=np.float32) if W is None else W.astype(np.float32).copy()
    try:_,W=cv2.findTransformECC(t,s,W,mode,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,it,1e-6),None,5);return W,True
    except cv2.error:return W,False
def sane(W):return .8<W[0,0]<1.25 and .8<W[1,1]<1.25 and abs(W[0,1])<.15 and abs(W[1,0])<.15
def run(SRC,REPO,OUT):
  for f in sorted(glob.glob(SRC+'/**/arkusz_sloty_*.png',recursive=True)):
    m=re.match(r'arkusz_sloty_([mf])_([a-z]+)_(.+)_('+'|'.join(SETN)+r')_p\d+\.png',os.path.basename(f))
    if not m:continue
    sx,cl,pose,st=m.groups();k=f'{sx}_{cl}_{pose}'
    base=np.asarray(Image.open(f'{REPO}/assets/hero/h_p_{k}.webp').convert('RGBA')).astype(np.float32)/255
    B=base[:,0:480];Ba=B[...,3];G1=gray(B[...,:3],Ba);G1b=cv2.GaussianBlur(G1,(0,0),4)
    sh=cv2.resize(np.asarray(Image.open(f).convert('RGB')),(1440,1200),interpolation=cv2.INTER_AREA)
    CL=[];R=[None]*6
    for i in range(6):
        c=sh[(i//3)*600:(i//3+1)*600,(i%3)*480:(i%3+1)*480];cf,ca=key(c);CL.append((cf,ca,gray(cf,ca)))
    def fit(i,inits):
        cf,ca,g=CL[i];best=None
        for W0 in inits:
            Wt,ok=ecc(G1b,cv2.GaussianBlur(g,(0,0),4),cv2.MOTION_TRANSLATION,W0)
            Wa,ok2=ecc(G1,g,cv2.MOTION_AFFINE,Wt)
            if ok2 and sane(Wa):
                wa_=cv2.warpAffine(ca,Wa,(480,600),flags=cv2.INTER_LINEAR+cv2.WARP_INVERSE_MAP)
                sc=((wa_>.5)&(Ba>.5)).sum()/max(1,((wa_>.5)|(Ba>.5)).sum())
                if best is None or sc>best[0]:best=(sc,Wa)
        return best
    for i in range(6):
        (dx,dy),_=cv2.phaseCorrelate(G1b.astype(np.float64),cv2.GaussianBlur(CL[i][2],(0,0),4).astype(np.float64))
        ys,xs=np.where(Ba>.5);yc,xc=np.where(CL[i][1]>.5);sc=(yc.max()-yc.min())/max(1,ys.max()-ys.min())
        Wb=np.float32([[sc,0,(xc.min()+xc.max())/2-sc*(xs.min()+xs.max())/2],[0,sc,yc.max()-sc*ys.max()]])
        R[i]=fit(i,[np.float32([[1,0,dx],[0,1,dy]]),Wb])
    for rep in range(2):
        for i in range(6):
            others=[R[j][1] for j in sorted(range(6),key=lambda j:(j//3!=i//3,abs(j-i))) if j!=i and R[j] and R[j][0]>.6]
            if R[i] is None or R[i][0]<.6:
                b=fit(i,others[:3])
                if b and (R[i] is None or b[0]>R[i][0]):R[i]=b
    WS=[]
    for i in range(6):
        cf,ca,_=CL[i];Wa=R[i][1] if R[i] else np.eye(2,3,dtype=np.float32)
        WS.append((cv2.warpAffine(cf,Wa,(480,600),flags=cv2.INTER_LINEAR+cv2.WARP_INVERSE_MAP),cv2.warpAffine(ca,Wa,(480,600),flags=cv2.INTER_LINEAR+cv2.WARP_INVERSE_MAP),R[i][0] if R[i] else 0))
    Mf=np.median(np.stack([q[0]*q[1][...,None] for q in WS]),0);Ma=np.median(np.stack([q[1] for q in WS]),0);Mf=Mf/np.maximum(Ma[...,None],1e-3)
    hm=cv2.cvtColor((np.clip(Mf,0,1)*255).astype(np.uint8),cv2.COLOR_RGB2HSV)
    skc=lambda h:(((h[...,0]<=16)|(h[...,0]>=170))&(h[...,1]>30)&(h[...,1]<140)&(h[...,2]>140))
    skm=skc(hm)&(Ma>.5);sc_=np.median(Mf[skm],0) if skm.sum()>50 else np.array([1,.8,.7]);msk=cv2.dilate(skm.astype(np.uint8),np.ones((15,15),np.uint8))>0
    frames=[B]
    for i in range(6):
        cf,ca,_=WS[i];d=np.sqrt(((cf-Mf)**2).sum(-1))*np.minimum(ca,1)
        mm=((d>.16)&(ca>.5))|((ca>.5)&(Ma<.5))
        hsv=cv2.cvtColor((cf*255).astype(np.uint8),cv2.COLOR_RGB2HSV);mm&=~(skc(hsv)&msk&(np.sqrt(((cf-sc_)**2).sum(-1))<.10))
        zone=cv2.dilate((base[:,(i+1)*480:(i+2)*480,3]>.1).astype(np.uint8),np.ones((61,61),np.uint8))>0
        if i==2:
            ys=np.where(zone.any(1))[0]
            if len(ys):zone=np.zeros_like(zone);zone[ys.min():,:]=True
        mm=cv2.morphologyEx(mm.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8));mm=cv2.morphologyEx(mm,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8)).astype(bool)&zone
        lab,n=ndimage.label(mm)
        if n:
            sz=ndimage.sum(np.ones_like(mm),lab,range(1,n+1));mx=sz.max();mm=np.isin(lab,[j+1 for j,v in enumerate(sz) if v>max(150,mx*.04)])
        hl=ndimage.binary_fill_holes(mm)&~mm;lh,nh=ndimage.label(hl)
        if nh:
            hs=ndimage.sum(np.ones_like(hl),lh,range(1,nh+1));mm=mm|np.isin(lh,[j+1 for j,v in enumerate(hs) if v<350])
        if i in (4,5):mm=mm|(cv2.morphologyEx(mm.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((17,17),np.uint8)).astype(bool)&(Ma>.5))
        mm&=(ca>.3)
        a=cv2.GaussianBlur(mm.astype(np.float32),(3,3),0)*ca
        if st=='arcymag' and i==4:a=np.where(mm,1.0,a)
        frames.append(np.dstack([cf,a]))
    Image.fromarray((np.clip(np.concatenate(frames,1),0,1)*255).astype(np.uint8),'RGBA').save(f'{OUT}/h_p_{k}_{st}.webp',quality=86,method=6)
    print(k,st,'dopasowanie',[round(float(q[2]),2) for q in WS],flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],sys.argv[3] if len(sys.argv)>3 else sys.argv[2]+'/assets/hero')
