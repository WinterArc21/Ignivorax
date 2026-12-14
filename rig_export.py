"""Skeleton + skin weights for the neutral pose (model.py --rig) -> web/model.txt"""
import numpy as np, fast_simplification as fs, os, json, gzip, base64
from scipy.spatial import cKDTree
from scipy import sparse
os.chdir(os.path.dirname(os.path.abspath(__file__))); os.makedirs('web',exist_ok=True)
D=np.load('model_rig.npz')
HO=D['meta'][:3]; HS=float(D['meta'][3]); HR=D['HR']; JAW=D['jawpivot']; SP=D['SP']
def ss(a,b,x):
    t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def normals(v,f):
    fn=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]); n=np.zeros_like(v)
    for k in range(3):
        for c in range(3): n[:,c]+=np.bincount(f[:,k],fn[:,c],len(v))
    return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)

# ---------- skeleton (joint = where the bone pivots) ----------
J=[('root',None,(-0.65,0,3.05)),('spine1','root',(0.35,0,3.12)),('chest','spine1',(1.35,0,3.25)),
   ('neck1','chest',(2.05,0,3.62)),('neck2','neck1',(2.62,0,4.18)),('head','neck2',(3.05,0,4.52)),('jaw','head',tuple(JAW)),
   ('tail1','root',(-1.45,0,3.12)),('tail2','tail1',(-2.5,0,3.05)),('tail3','tail2',(-3.55,0,3.03)),('tail4','tail3',(-4.55,0,3.09)),('tail5','tail4',(-5.5,0,3.26))]
for S,s in (('R',-1),('L',1)):
    J+=[('thigh'+S,'root',(-0.60,s*0.56,3.02)),('shin'+S,'thigh'+S,(0.20,s*0.84,2.10)),('meta'+S,'shin'+S,(-0.55,s*0.86,1.05)),('foot'+S,'meta'+S,(-0.15,s*0.88,0.22)),
        ('uarm'+S,'chest',(1.78,s*0.52,3.02)),('farm'+S,'uarm'+S,(1.70,s*0.83,2.40)),('hand'+S,'farm'+S,(2.24,s*0.79,2.22))]
J+=[('wattle','neck2',(3.05,0,3.95))]
NAMES=[j[0] for j in J]; BI={n:i for i,n in enumerate(NAMES)}; NB=len(J)

arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(SP[:,:3],axis=0),axis=1))]
tree=cKDTree(SP[:,:3])
def arc_of(p):
    _,i=tree.query(p); t=np.gradient(SP[:,:3],axis=0); t/=np.linalg.norm(t,axis=1,keepdims=True)
    return arc[i]+np.einsum('...j,...j->...',p-SP[i,:3],t[i])
sj={n:float(arc_of(np.array(p,float))) for n,_,p in J}
# (bone, from-arc, to-arc, blend half-width) along tail tip -> head
SEG=[('tail5',-9,sj['tail5'],.45),('tail4',sj['tail5'],sj['tail4'],.45),('tail3',sj['tail4'],sj['tail3'],.45),('tail2',sj['tail3'],sj['tail2'],.45),
     ('tail1',sj['tail2'],sj['tail1'],.45),('root',sj['tail1'],sj['spine1'],.45),('spine1',sj['spine1'],sj['chest'],.42),('chest',sj['chest'],sj['neck1'],.36),
     ('neck1',sj['neck1'],sj['neck2'],.32),('neck2',sj['neck2'],sj['head']+.15,.30),('head',sj['head']+.15,99,.30)]
def axial(p):
    s=arc_of(p); W=np.zeros((len(p),NB),np.float32)
    for n,lo,hi,b in SEG: W[:,BI[n]]=ss(lo-b,lo+b,s)*(1-ss(hi-b,hi+b,s))
    return W/np.maximum(W.sum(1,keepdims=True),1e-6)
def head_local(p): return ((p-HO)@HR)/HS
def head_and_jaw(p,W):
    h=head_local(p); x,y,z=h.T
    hm=ss(-0.45,0.10,x)*ss(1.4,1.0,np.abs(y))*ss(-1.5,-1.0,z)*ss(1.6,1.3,z)*ss(2.5,2.1,x)
    W=W*(1-hm)[:,None]; W[:,BI['head']]+=hm
    q=h-np.array((0.02,0,0)); phi=np.degrees(np.arctan2(-q[:,2],q[:,0])); r=np.hypot(q[:,0],q[:,2])
    jaw=ss(8,21,phi)*ss(0.02,0.42,q[:,0])*ss(2.15,1.85,r)*ss(95,60,phi)*ss(0.75,0.5,np.abs(q[:,1]))
    W=W*(1-jaw)[:,None]; W[:,BI['jaw']]+=jaw
    return W

v,f=D['v'],D['f']
# ---------- skin weights on the dense mesh ----------
names=[str(n) for n in D['limb_names']]; ld=D['limbd']
body=np.exp(-np.maximum(D['bodyd'],0)/0.06)+2e-3
E=np.exp(-np.maximum(ld,0)/0.055); E[E<0.02]=0
for k,n in enumerate(names):
    if n.startswith('thigh'): E[:,k]*=ss(3.55,2.70,v[:,2])
    if n.startswith('uarm'):  E[:,k]*=ss(3.45,2.80,v[:,2])
    if n.startswith(('shin','meta','foot','farm','hand')): E[:,k]*=1.6   # keep limbs crisp against the body
W=axial(v)*body[:,None].astype(np.float32)
for k,n in enumerate(names): W[:,BI[n]]+=E[:,k]
W/=W.sum(1,keepdims=True)
e=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
A=sparse.coo_matrix((np.ones(len(e),np.float32),(e[:,0],e[:,1])),(len(v),len(v))).tocsr(); A=A+A.T; A.data[:]=1
A=sparse.diags((1/np.asarray(A.sum(1)).ravel()).astype(np.float32))@A
for _ in range(40): W=0.3*W+0.7*(A@W)
W=head_and_jaw(v,W)
wm=D['wat']*ss(4.0,3.45,v[:,2])
W=W*(1-wm)[:,None]; W[:,BI['wattle']]+=wm

def rigid(n,bone):
    W=np.zeros((n,NB),np.float32); W[:,BI[bone]]=1; return W
P=[];N=[];C=[];M=[];WW=[];F=[];base=0
def add(pv,pf,pc,pn,mat,rough,scal,w):
    global base
    br=np.exp(-(((pv[:,0]-0.8)/1.0)**2+((pv[:,2]-3.0)/0.8)**2))*ss(1.9,2.3,pv[:,2])
    one=np.ones(len(pv))
    P.append(pv);N.append(pn);C.append(pc);WW.append(w);F.append(pf+base)
    M.append(np.stack([mat*one,rough*255*one,scal*255*one,br*255],1)); base+=len(pv)
Cs=D['c'].copy()                      # soften per-scale colour speckle, which aliases on the lighter mesh
for _ in range(4): Cs=0.35*Cs+0.65*(A@Cs)
sv,sf=fs.simplify(v.astype(np.float32),f.astype(np.int32),target_reduction=0.52,agg=3)
sv=np.asarray(sv,np.float32); sf=np.asarray(sf,np.int32)
_,i=cKDTree(v).query(sv,workers=2)
add(sv,sf,Cs[i],D['n'][i],0,D['rough'][i],D['scal'][i],W[i])
for mat,name,rough,scal in [(1,'teeth',0.25,0),(2,'claws',0.28,0),(3,'eyes',0.05,0),(4,'sail',0.45,0.5),(5,'spines',0.45,0),(6,'saliva',0.05,0)]:
    pv,pf,pc=D[name+'_v'],D[name+'_f'],D[name+'_c']
    if name=='teeth':
        k=14*14+1; w=rigid(len(pv),'head')
        for t in range(len(pv)//k):
            sl=slice(t*k,(t+1)*k)
            if pv[sl][-1][2]>pv[sl][:14].mean(0)[2]: w[sl]=rigid(k,'jaw')
    elif name=='claws':
        k=18*16+1; w=np.vstack([rigid(k,str(tag)) for tag in D['claw_tags']]); assert len(w)==len(pv)
    elif name=='eyes': w=rigid(len(pv),'head')
    elif name=='saliva':
        t=np.tile(np.repeat(np.linspace(0,1,40),7),len(pv)//280).astype(np.float32)[:,None]
        w=rigid(len(pv),'head')*(1-t)+rigid(len(pv),'jaw')*t
    else:       # sail membrane and rods follow the back underneath them
        q=pv.copy(); q[:,2]=np.interp(pv[:,0],SP[:,0],SP[:,2]+SP[:,4]); w=axial(q)
    add(pv,pf,pc,normals(pv.astype(float),pf),mat,rough,scal,w)
P=np.vstack(P);N=np.vstack(N);C=np.vstack(C);M=np.vstack(M);WW=np.vstack(WW);F=np.vstack(F)
# four strongest bones per vertex
idx=np.argsort(-WW,axis=1)[:,:4]; top=np.take_along_axis(WW,idx,1); top/=top.sum(1,keepdims=True)
q=np.round(top*255).astype(np.int32); q[:,0]+=255-q.sum(1)
nv=len(P); lo=P.min(0);hi=P.max(0)
pos=np.zeros((nv,4),np.uint16); pos[:,:3]=np.round((P-lo)/(hi-lo)*65535)
nrm=np.zeros((nv,4),np.int8); nrm[:,:3]=np.round(np.clip(N,-1,1)*127)
col=np.zeros((nv,4),np.uint8); col[:,:3]=np.round(np.sqrt(np.clip(C,0,1))*255)
head=json.dumps(dict(nv=nv,ni=F.size,ns=int(D['saliva_f'].size),lo=lo.tolist(),hi=hi.tolist(),
     bones=[[n,p,[round(float(c),4) for c in j]] for n,p,j in J])).encode()
head+=b' '*((-len(head)-4)%4)
blob=np.uint32(len(head)).tobytes()+head+b''.join(a.tobytes() for a in (pos,nrm,col,M.astype(np.uint8),idx.astype(np.uint8),q.astype(np.uint8),F.astype(np.uint32)))
open('web/model.txt','wb').write(base64.b64encode(gzip.compress(blob,9,mtime=0)))
np.savez('rig_debug.npz',v=sv,f=sf,w=W[i])
print('verts',nv,'bones',NB,'MB',os.path.getsize('web/model.txt')/1e6)
for n in ('thighR','shinR','footR','uarmR','jaw','head','wattle','tail5'):
    print(n,int((W[:,BI[n]]>0.5).sum()),end='; ')
