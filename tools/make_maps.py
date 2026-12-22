import cv2,numpy as np,base64,sys
im=cv2.imread(sys.argv[1]); out=sys.argv[2]
m=np.full(im.shape[:2],cv2.GC_BGD,np.uint8)
m[440:1080,385:700]=cv2.GC_PR_BGD
P=int(cv2.GC_PR_FGD);F=int(cv2.GC_FGD)
cv2.ellipse(m,(555,520),(48,66),0,0,360,P,-1)
m[570:800,475:645]=P; m[790:1000,440:615]=P; m[930:1070,405:605]=P
for a in([[536,453],[550,448],[565,450],[580,462],[592,485],[602,510],[612,535],[616,550],[590,550],[555,480]],[[525,480],[565,470],[590,560],[620,600],[625,740],[500,750],[505,600]],[[470,800],[600,800],[600,980],[575,980],[555,860],[475,890],[470,930],[450,930],[435,850]],[[410,970],[440,935],[485,955],[490,985],[410,988]],[[545,1060],[565,995],[600,1000],[598,1040]],[[645,620],[680,720],[650,725]]):
    cv2.fillPoly(m,[np.array(a)],F)
B=int(cv2.GC_BGD)
for a in([[534,815],[520,828],[500,845],[481,867],[485,885],[485,925],[494,945],[496,965],[500,978],[500,1080],[530,1080],[555,985],[565,975],[561,900],[553,865]],[[385,985],[400,996],[498,992],[530,1000],[532,1080],[385,1080]],[[385,780],[420,840],[422,865],[438,920],[433,945],[425,955],[398,973],[385,973]],[[614,940],[700,940],[700,1080],[608,1080],[606,1000]]):
    cv2.fillPoly(m,[np.array(a)],B)
cv2.grabCut(im,m,None,np.zeros((1,65)),np.zeros((1,65)),6,cv2.GC_INIT_WITH_MASK)
mask=np.where((m==1)|(m==3),255,0).astype(np.uint8)
mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3)))
g=(0.15*im[:,:,0]+0.45*im[:,:,1]+0.40*im[:,:,2]).astype(np.uint8)
def norm(x,sel,lo,hi):
    a,z=np.percentile(x[sel],[lo,hi]); return np.clip((x-a)/(z-a),0,1)
c=cv2.createCLAHE(2.2,(5,5)).apply(cv2.GaussianBlur(g,(0,0),1.6)).astype(np.float32)
c=c+.8*(c-cv2.GaussianBlur(c,(0,0),8))
bg=norm(c,mask==0,2,99)**1.35*.6
p=g.astype(np.float32); p=p+1.1*(p-cv2.GaussianBlur(p,(0,0),2.5))
fg=.14+.86*norm(p,mask>0,2,97)**.66
s=cv2.GaussianBlur(mask,(0,0),1)/255.
halo=1-.55*np.clip(cv2.GaussianBlur(cv2.dilate(mask,np.ones((9,9))),(0,0),5)/255.,0,1)
photo=((bg*halo*(1-s)+fg*s)*255).clip(0,255).astype(np.uint8)
photo=cv2.resize(photo,(720,720),interpolation=cv2.INTER_AREA)
x,y,w,k=501,461,80,8
b=cv2.resize(g[y:y+w,x:x+w].astype(np.float32),(w*k,w*k),interpolation=cv2.INTER_LANCZOS4)
b=cv2.bilateralFilter(b,7,14,k); b=b+.6*(b-cv2.GaussianBlur(b,(0,0),k*1.1))
b=norm(b,np.ones(b.shape,bool),2,98)**.82
b*=np.clip(cv2.GaussianBlur(cv2.resize(mask[y:y+w,x:x+w],(w*k,w*k),interpolation=cv2.INTER_CUBIC),(0,0),4)/255.,0,1)
eyes=(b.clip(0,1)*255).astype(np.uint8)
js=''.join(f'"{n}":"data:image/jpeg;base64,{base64.b64encode(cv2.imencode(".jpg",a,[1,86])[1]).decode()}",' for n,a in(('photo',photo),('eyes',eyes)))
open(out,'w').write('window.MAPS={'+js+'};\n')
