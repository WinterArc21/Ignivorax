import numpy as np, ctypes, time, os, sys
RIG='--rig' in sys.argv          # symmetric, straight-ahead bind pose for animation
yy=lambda v: 0.0 if RIG else v
GROUPS={}; CLAW_TAGS=[]
HERE=os.path.dirname(os.path.abspath(__file__))
from scipy.spatial import cKDTree
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from skimage.measure import marching_cubes
T0=time.time()
lib=ctypes.CDLL(os.path.join(HERE,'libsdf.so'))
FP=ctypes.POINTER(ctypes.c_float)
def fp(a): return a.ctypes.data_as(FP)
H=0.016
LO=np.array([-7.0,-1.8,-0.1]); HI=np.array([5.8,1.7,6.1])
N=((HI-LO)/H).astype(int)+1
class Grid(ctypes.Structure): _fields_=[('nx',ctypes.c_int),('ny',ctypes.c_int),('nz',ctypes.c_int),('x0',ctypes.c_float),('y0',ctypes.c_float),('z0',ctypes.c_float),('h',ctypes.c_float)]
G=Grid(*N.tolist(),*LO.tolist(),H)
def field(): return np.full(tuple(N),10.0,np.float32)
def arr(prims): return np.array([p+[0]*(16-len(p)) for p in prims],np.float32)
def apply(F,prims,k=0.0,op=0):
    P=arr(prims); lib.apply(fp(F),ctypes.byref(G),fp(P),len(prims),ctypes.c_float(k),op)
def carve(F,prims,k=0.02): apply(F,prims,k,1)
V=lambda *a: np.array(a,float)
def unit(v): v=np.asarray(v,float); return v/np.linalg.norm(v)
def tube(a,b,wa,ha,wb=None,hb=None,up=(0,0,1)):
    return [0,*a,*b,wa,ha,wa if wb is None else wb,ha if hb is None else hb,*up]
def ell(c,r,ax=(1,0,0),ay=(0,1,0)): return [1,*c,*r,*ax,*ay]
def box(c,r,ax=(1,0,0),ay=(0,1,0)): return [2,*c,*r,*ax,*ay]
def chain(pts,up=(0,0,1)):
    return [tube(a[0],b[0],a[1],a[2],b[1],b[2],up) for a,b in zip(pts[:-1],pts[1:])]
def catmull(ctrl,n=8):
    c=np.array(ctrl,float); c=np.vstack([2*c[0]-c[1],c,2*c[-1]-c[-2]]); out=[]
    for i in range(1,len(c)-2):
        p0,p1,p2,p3=c[i-1:i+3]
        for t in np.linspace(0,1,n,endpoint=False):
            out.append(0.5*((2*p1)+(-p0+p2)*t+(2*p0-5*p1+4*p2-p3)*t*t+(-p0+3*p1-3*p2+p3)*t**3))
    out.append(c[-2]); return np.array(out)

# ---------------- head frame ----------------
def Rz(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def Ry(a): c,s=np.cos(a),np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def Rx(a): c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
HO=V(3.30,yy(-0.30),4.45); HS=1.24
HR=Rz(np.radians(yy(-24)))@Ry(np.radians(3))@Rx(np.radians(yy(5)))
GAPE=np.radians(33); HINGE=V(0.02,0,0.0); JR=Ry(GAPE)
def hw(p): return HO+HS*(HR@np.asarray(p,float))
def jl(p): return HINGE+JR@(np.asarray(p,float)-HINGE)   # jaw-local -> head-local
def jw(p): return hw(jl(p))
def htube(a,b,wa,ha,wb=None,hb=None,f=hw,R=HR):
    wb=wa if wb is None else wb; hb=ha if hb is None else hb
    return tube(f(a),f(b),wa*HS,ha*HS,wb*HS,hb*HS,R[:,2])
def hell(c,r,f=hw,R=HR,pitch=0.0):
    M=R@Ry(pitch); return ell(f(c),np.asarray(r)*HS,M[:,0],M[:,1])
def jtube(*a,**k): return htube(*a,f=jw,R=HR@JR,**k)
def jell(c,r,pitch=0.0): return hell(c,r,f=jw,R=HR@JR,pitch=pitch)
def hchain(pts,f=hw,R=HR): return [htube(a[0],b[0],a[1],a[2],b[1],b[2],f=f,R=R) for a,b in zip(pts[:-1],pts[1:])]
def jchain(pts): return hchain(pts,f=jw,R=HR@JR)

# ---------------- body ----------------
neck_end=hw((-0.28,0,0.20))
spine_ctrl=[ # x,y,z,halfwidth,halfheight
 (-6.75,yy(0.95),3.62,0.015,0.02),(-5.8,yy(0.80),3.32,0.075,0.10),(-4.6,yy(0.45),3.08,0.165,0.23),(-3.3,yy(0.10),3.02,0.29,0.39),
 (-2.0,yy(0.00),3.12,0.47,0.62),(-0.8,yy(0.00),3.24,0.66,0.84),(0.25,yy(0.00),3.12,0.70,0.95),(1.15,yy(0.00),3.18,0.66,0.93),
 (1.90,yy(-0.02),3.50,0.52,0.77),(2.45,yy(-0.07),4.02,0.38,0.57),(2.88,yy(-0.14),4.45,0.33,0.46),(*neck_end,0.34,0.40)]
SP=catmull(spine_ctrl,8)
B=field()
apply(B,chain([(p[:3],max(p[3],.012),max(p[4],.015)) for p in SP]))
muscles=[]
for s in (-1,1):
    muscles+= [ell((-0.65,s*0.40,3.20),(0.90,0.36,0.74)),
               ell((1.62,s*0.40,3.28),(0.48,0.26,0.66),unit((1,0,-0.45)),(0,1,0))]
apply(B,muscles,0.16)
for s in (-1,1):
    apply(B,[tube((-1.0,s*0.28,3.0),(-3.4,yy(0.08)+s*0.08,2.98),0.28,0.36,0.09,0.12)],0.14)
    apply(B,[tube((1.6,s*0.30,3.55),(3.05,yy(-0.22)+s*0.20,4.55),0.22,0.28,0.11,0.13)],0.10)
    apply(B,[tube((-0.2,s*0.55,2.75),(1.3,s*0.52,2.85),0.12,0.28,0.1,0.2)],0.16)
apply(B,[ell((0.15,0,2.72),(1.0,0.58,0.62)),ell((1.62,0,2.80),(0.55,0.42,0.52))],0.18)
apply(B,[ell((-0.55,0,2.45),(0.34,0.2,0.3),unit((1,0,0.6)),(0,1,0))],0.2)
# ---- legs ----
legs=[]; claws=[]
def leg(hip,knee,ank,ball,toes,s):
    S_='R' if s<0 else 'L'
    hip,knee,ank,ball=map(np.array,(hip,knee,ank,ball)); X=(1,0,0)
    a=[tube(hip,knee,0.42,0.76,0.24,0.34,X),ell(hip*0.55+knee*0.45+V(-0.08,s*0.05,0.05),(0.46,0.33,0.80),unit(np.cross((0,1,0),knee-hip)),(0,1,0))]
    apply(B,a,0.11); legs.extend(a); GROUPS['thigh'+S_]=a
    b=[tube(knee,ank,0.24,0.33,0.13,0.155,X),ell(knee*0.70+ank*0.30+V(-0.13,0,-0.02),(0.23,0.21,0.50),unit(np.cross((0,1,0),ank-knee)),(0,1,0))]
    apply(B,b,0.09); legs.extend(b); GROUPS['shin'+S_]=b
    c=[tube(ank,ball,0.155,0.175,0.155,0.14,X),ell(ank+V(-0.04,0,0.02),(0.18,0.16,0.21)),ell(ball+V(0,0,0.02),(0.23,0.23,0.155))]
    apply(B,c,0.07); legs.extend(c); GROUPS['meta'+S_]=c
    for t in toes:
        t=np.array(t); m=ball*0.45+t*0.55; m[2]=0.17
        d=[tube(ball,m,0.14,0.135,0.115,0.11),tube(m,t,0.11,0.108,0.078,0.078),ell(m,(0.132,0.128,0.125)),ell(ball*0.3+m*0.7+V(0,0,-0.07),(0.12,0.09,0.06))]
        apply(B,d,0.035); legs.extend(d); GROUPS.setdefault('foot'+S_,[]).extend(d)
        fwd=unit(t-ball); fwd[2]=0; fwd=unit(fwd)
        claws.append((t+fwd*0.01+V(0,0,0.015),unit(fwd+V(0,0,0.18)),V(0,0,-1),0.34,0.074,0.34)); CLAW_TAGS.append('foot'+S_)
    dc=ank*0.35+ball*0.65+V(0.02,-s*0.14,0)
    apply(B,[tube(dc+V(-0.08,s*0.05,0.05),dc+V(0.06,-s*0.05,-0.04),0.06,0.06,0.045,0.045)],0.03)
    claws.append((dc+V(0.06,-s*0.05,-0.04),unit((0.6,-s*0.3,-0.2)),V(0,0,-1),0.17,0.04,0.45)); CLAW_TAGS.append('meta'+S_)
if RIG:
    for s_ in (-1,1):
        leg((-0.60,s_*0.56,3.02),(0.20,s_*0.84,2.10),(-0.55,s_*0.86,1.05),(-0.15,s_*0.88,0.22),[(0.52,s_*0.88,0.085),(0.37,s_*0.59,0.085),(0.34,s_*1.21,0.085)],s_)
else:
    leg((-0.45,-0.55,3.02),(0.62,-0.86,2.12),(0.00,-0.88,0.98),(0.48,-0.90,0.21),[(1.14,-0.90,0.085),(0.99,-0.60,0.085),(0.96,-1.23,0.085)],-1)
    leg((-0.72,0.55,3.02),(-0.10,0.86,2.00),(-1.22,0.86,1.14),(-1.00,0.90,0.24),[(-0.36,0.90,0.085),(-0.50,0.62,0.085),(-0.54,1.21,0.085)],1)
# ---- arms: short, thick, two hooked fingers ----
def arm(sh,el,wr,f1,f2,s):
    S_='R' if s<0 else 'L'
    sh,el,wr=map(np.array,(sh,el,wr))
    a=[tube(sh,el,0.19,0.25,0.12,0.14,(1,0,0))]; apply(B,a,0.09); GROUPS['uarm'+S_]=a
    b=[tube(el,wr,0.13,0.17,0.08,0.10),ell(el,(0.14,0.13,0.14))]; apply(B,b,0.05); GROUPS['farm'+S_]=b
    for f in (f1,f2):
        f=np.array(f); m=(wr+f[0])/2+V(0,0,0.05)
        c=[tube(wr,f[0],0.082,0.085,0.064,0.066),tube(f[0],f[1],0.064,0.066,0.046,0.046),ell(f[0],(0.072,0.072,0.072))]
        apply(B,c,0.028); legs.extend(c); GROUPS.setdefault('hand'+S_,[]).extend(c)
        claws.append((f[1],unit(f[1]-f[0]+V(0.10,0,0.02)),V(-0.3,0,-1),0.24,0.048,0.62)); CLAW_TAGS.append('hand'+S_)
    legs.extend(a+b)
if RIG:
    for s_ in (-1,1):
        arm((1.78,s_*0.52,3.02),(1.70,s_*0.83,2.40),(2.24,s_*0.79,2.22),((2.46,s_*0.71,2.18),(2.59,s_*0.68,2.03)),((2.44,s_*0.92,2.15),(2.55,s_*0.98,1.99)),s_)
else:
    arm((1.78,-0.52,3.02),(1.68,-0.83,2.40),(2.20,-0.80,2.20),((2.42,-0.72,2.15),(2.55,-0.69,2.00)),((2.40,-0.93,2.12),(2.51,-0.99,1.96)),-1)
    arm((1.80,0.52,3.02),(1.82,0.83,2.40),(2.36,0.78,2.30),((2.58,0.70,2.27),(2.71,0.67,2.13)),((2.56,0.91,2.24),(2.67,0.97,2.09)),1)
# ---- throat + wattles ----
apply(B,[tube(jw((0.55,0,-0.20)),(2.72,yy(-0.12),3.80),0.10,0.14,0.27,0.30)],0.14)
apply(B,[tube(jw((0.05,0,-0.18)),(2.45,yy(-0.07),3.75),0.18,0.20,0.25,0.28)],0.16)
wattle=[]
for s in (-1,1):
    y=yy(-0.17)+s*0.085
    w=chain([((3.02,y,4.02),0.065,0.13),((3.20,y+s*0.06,3.64),0.055,0.17),((3.18,y+s*0.11,3.30),0.068,0.135),((3.12,y+s*0.125,3.06),0.052,0.07)],(1,0,0))
    apply(B,w,0.05); wattle+=w
print('body',time.time()-T0)

# ---------------- upper head ----------------
U=field()
apply(U,hchain([((-0.22,0,0.22),0.36,0.34),((0.18,0,0.29),0.405,0.385),((0.50,0,0.30),0.37,0.38),((1.00,0,0.26),0.265,0.31),((1.45,0,0.20),0.225,0.255),((1.66,0,0.16),0.18,0.19)]))
for s in (-1,1):
    apply(U,[hell((-0.02,s*0.27,0.14),(0.30,0.17,0.32))],0.09)
    apply(U,[hell((0.26,s*0.315,0.12),(0.30,0.12,0.15),pitch=-0.12)],0.05)
    apply(U,hchain([((0.12,s*0.30,0.50),0.08,0.07),((0.44,s*0.31,0.53),0.10,0.085),((0.75,s*0.23,0.46),0.06,0.05)]),0.06)
    # snout flank hollow (in front of the eye)
    carve(U,[hell((0.78,s*0.385,0.32),(0.27,0.085,0.13),pitch=0.12)],0.09)
casque=hchain([((1.16,0,0.50),0.055,0.045),((0.82,0,0.69),0.078,0.17),((0.50,0,0.84),0.066,0.235),((0.24,0,1.02),0.046,0.15),((0.02,0,1.17),0.016,0.035)])+[hell((0.64,0,0.62),(0.52,0.12,0.17),pitch=-0.08)]
apply(U,casque,0.075)
rng=np.random.default_rng(4)
for x in np.linspace(0.92,1.55,7):      # rugose ridge along the nose
    z=np.interp(x,[0.9,1.0,1.45,1.66],[0.585,0.57,0.455,0.35])
    for s in (-1,1):
        apply(U,[hell((x+rng.uniform(-.02,.02),s*0.07,z-0.035),(0.055,0.04,0.045))],0.035)
carve(U,[box(hw((1.10,0,-0.47)),V(1.08,0.62,0.44)*HS,HR[:,0],HR[:,1])],0.035)
lip=[(0.14,0.355,0.065),(0.55,0.315,0.035),(1.00,0.235,0.030),(1.42,0.160,0.035),(1.66,0.075,0.060),(1.74,0.0,0.085)]
for s in (-1,1):
    apply(U,hchain([((x,s*y,z),0.07,0.062) for x,y,z in lip]),0.035)
    lp=np.array(lip)
    for x in np.arange(0.20,1.70,0.105):
        y=np.interp(x,lp[:,0],lp[:,1]); apply(U,[hell((x,s*(y+0.040),0.085),(0.052,0.030,0.044))],0.008)
carve(U,[hell((0.90,0,-0.075),(0.92,0.170,0.165))],0.03)

# ---------------- lower jaw ----------------
L=field()
for s in (-1,1):
    apply(L,jchain([((-0.08,s*0.305,-0.07),0.115,0.20),((0.45,s*0.255,-0.18),0.100,0.205),((1.05,s*0.175,-0.185),0.088,0.165),((1.45,s*0.095,-0.145),0.080,0.118),((1.60,s*0.02,-0.12),0.070,0.09)]),0.03)
    apply(L,[jell((0.10,s*0.27,-0.12),(0.27,0.115,0.21))],0.06)
    for x in np.arange(0.35,1.55,0.11):
        y=np.interp(x,[0.0,0.45,1.05,1.45,1.60],[0.31,0.255,0.175,0.095,0.02]); apply(L,[jell((x,s*(y+0.068),-0.045),(0.052,0.030,0.042))],0.008)
apply(L,jchain([((0.0,0,-0.20),0.27,0.14),((0.7,0,-0.23),0.17,0.11),((1.42,0,-0.185),0.095,0.08)]),0.07)
apply(L,[jell((1.53,0,-0.14),(0.14,0.10,0.105))],0.05)
carve(L,[jell((0.80,0,0.035),(0.86,0.165,0.150))],0.028)
tongue=jchain([((0.02,0,-0.14),0.115,0.055),((0.55,0,-0.095),0.125,0.042),((0.95,0,-0.085),0.095,0.032),((1.22,0,-0.08),0.05,0.022),((1.34,0,-0.05),0.018,0.012)])
apply(L,tongue,0.02)

# ---------------- probing, eyes, nostrils ----------------
def sample(F,p):
    q=(np.atleast_2d(p)-LO)/H; i=np.clip(q.astype(int),0,N-2); f=q-i; out=0
    for dx in (0,1):
     for dy in (0,1):
      for dz in (0,1):
        w=(f[:,0] if dx else 1-f[:,0])*(f[:,1] if dy else 1-f[:,1])*(f[:,2] if dz else 1-f[:,2])
        out=out+w*F[i[:,0]+dx,i[:,1]+dy,i[:,2]+dz]
    return out
def probe(F,start,d,maxd=1.0):
    """march from start along d until the sign of F changes; return the surface point"""
    d=unit(d); ts=np.arange(0,maxd,H*0.5); pts=start+ts[:,None]*d; v=sample(F,pts)
    ch=np.nonzero(np.sign(v)!=np.sign(v[0]))[0]
    if len(ch)==0: return None
    j=ch[0]; a,b=v[j-1],v[j]; return pts[j-1]+(pts[j]-pts[j-1])*(a/(a-b))
krng=np.random.default_rng(9)
kn=[]
for i in range(150):
    x=krng.uniform(0.05,1.68); y=krng.uniform(-0.30,0.30)
    q=probe(U,hw((x,y,0.95 if abs(y)>0.12 else 0.56 if x>1.0 else 0.9)),-HR[:,2],0.9)
    if q is None or (abs(y)<0.11 and x<1.1): continue
    r=krng.uniform(0.020,0.046)*HS
    kn.append(ell(q-HR[:,2]*r*0.45,(r*1.25,r,r*0.8),HR[:,0],HR[:,1]))
for k_ in kn: apply(U,[k_],0.014)
EYE=[]
for s in (-1,1):
    ex,ez=0.40,0.355
    sp=probe(U,hw((ex,0,ez)),HR@V(0,s,0),0.9)
    ys=((HR.T@(sp-HO))/HS)[1]
    carve(U,[hell((ex,ys-s*0.005,ez),(0.122,0.11,0.094))],0.022)
    ring=[]
    for t in np.linspace(0,2*np.pi,17):
        up=np.sin(t)>0
        ring.append(((ex+0.126*np.cos(t),ys-s*(0.004+0.012*abs(np.cos(t))),ez+(0.094 if up else 0.087)*np.sin(t)),0.030 if up else 0.022,0.030 if up else 0.022))
    apply(U,hchain(ring),0.028)
    apply(U,hchain([((ex-0.15,ys-s*0.02,ez+0.065),0.028,0.028),((ex+0.0,ys+s*0.022,ez+0.138),0.062,0.048),((ex+0.17,ys-s*0.035,ez+0.085),0.028,0.028)]),0.035)
    EYE.append((hw((ex,ys-s*0.072,ez)),0.107*HS,unit(HR@V(0.42,s,0.0)),HR[:,2]))
for s in (-1,1):
    carve(U,[hell((1.50,s*0.215,0.27),(0.095,0.055,0.040),pitch=0.22)],0.02)
    apply(U,hchain([((1.39,s*0.19,0.315),0.026,0.024),((1.50,s*0.20,0.333),0.033,0.028),((1.61,s*0.165,0.29),0.024,0.022)]),0.025)

# ---------------- teeth ----------------
teeth=[]
def along(poly,ts):
    p=np.array(poly,float); d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    return np.stack([np.interp(ts*d[-1],d,p[:,k]) for k in range(3)],1)
rng=np.random.default_rng(11)
for s in (-1,1):
    up=[(0.40,s*0.305,0),(0.70,s*0.268,0),(1.00,s*0.220,0),(1.30,s*0.170,0),(1.55,s*0.112,0),(1.68,s*0.035,0)]
    sizes=[.085,.12,.10,.17,.23,.15,.25,.19,.13,.18,.20,.12,.11,.085]
    for i,(q,ln) in enumerate(zip(along(up,np.linspace(0,1,len(sizes))),sizes)):
        sp=probe(U,hw((q[0],q[1],0.20)),-HR[:,2],0.7)
        if sp is None: continue
        ln*=rng.uniform(.9,1.1)*HS
        dr=HR@unit((rng.uniform(-.14,.02),s*rng.uniform(.04,.17),-1))
        teeth.append((sp-dr*0.045,dr,-HR[:,0],ln+0.045,ln*0.235,0.22))
    lw=[(0.46,s*0.245,0),(0.80,s*0.200,0),(1.10,s*0.155,0),(1.40,s*0.092,0),(1.55,s*0.030,0)]
    sizes=[.07,.09,.075,.13,.16,.10,.15,.11,.09,.13,.12,.08]
    JZ=HR@JR[:,2]
    for q,ln in zip(along(lw,np.linspace(0,1,len(sizes))),sizes):
        sp=probe(L,jw((q[0],q[1],0.22)),-JZ,0.7)
        if sp is None: continue
        ln*=rng.uniform(.9,1.1)*HS
        dr=HR@JR@unit((rng.uniform(-.12,.02),s*rng.uniform(.04,.16),1))
        teeth.append((sp-dr*0.045,dr,-(HR@JR[:,0]),ln+0.045,ln*0.228,0.2))
print('teeth',len(teeth),time.time()-T0)

lib.combine(fp(B),fp(U),ctypes.c_size_t(B.size),ctypes.c_float(0.10))
lib.combine(fp(B),fp(L),ctypes.c_size_t(B.size),ctypes.c_float(0.055))
del U,L
# stretched skin at the mouth corners
for s in (-1,1):
    apply(B,[tube(hw((0.16,s*0.345,0.07)),jw((0.30,s*0.285,-0.07)),0.042,0.075,0.038,0.065,HR[:,0])],0.06)

# ---------------- mesh ----------------
def mesh(F):
    v,f,_,_=marching_cubes(F,0.0,spacing=(H,H,H),allow_degenerate=False)
    v=(v+LO).astype(np.float32); f=f.astype(np.int32)
    e=np.vstack([f[:,[0,1]],f[:,[1,2]]])
    A=sparse.coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),(len(v),len(v)))
    _,lab=connected_components(A,directed=False)
    cnt=np.bincount(lab); keep=cnt[lab]>4000
    remap=-np.ones(len(v),np.int64); remap[keep]=np.arange(keep.sum())
    f=remap[f[keep[f[:,0]]]].astype(np.int32); v=v[keep]
    vol=np.einsum('ij,ij->',v[f[:,0]].astype(float),np.cross(v[f[:,1]],v[f[:,2]]).astype(float))/6
    if vol<0: f=f[:,::-1].copy()
    print('parts kept',(cnt>4000).sum(),'volume',abs(vol))
    return v,f
v,f=mesh(B)
def adjacency(v,f):
    e=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]); A=sparse.coo_matrix((np.ones(len(e),np.float32),(e[:,0],e[:,1])),(len(v),len(v))).tocsr()
    A=(A+A.T); A.data[:]=1; d=np.asarray(A.sum(1)).ravel(); return sparse.diags((1/d).astype(np.float32))@A
A=adjacency(v,f)
for i in range(3):   # taubin smoothing
    v=v+0.55*(A@v-v); v=v-0.57*(A@v-v)
def normals(v,f):
    fn=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]); n=np.zeros_like(v)
    for k in range(3):
        for c in range(3): n[:,c]+=np.bincount(f[:,k],fn[:,c],len(v)).astype(np.float32)
    return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
n=normals(v,f)
print('mesh',len(v),len(f),time.time()-T0)

# ---------------- region masks ----------------
def noise(p,freq,oct=3):
    p=np.ascontiguousarray(p,np.float32); o=np.empty(len(p),np.float32); lib.vnoise(fp(p),len(p),ctypes.c_float(freq),oct,fp(o)); return o
def worley(p,freq):
    p=np.ascontiguousarray(p,np.float32); a,b,c=(np.empty(len(p),np.float32) for _ in range(3)); lib.worley(fp(p),len(p),ctypes.c_float(freq),fp(a),fp(b),fp(c)); return a,b,c
def dist(p,prims):
    P=arr(prims); p=np.ascontiguousarray(p,np.float32); o=np.empty(len(p),np.float32); lib.query(fp(p),len(p),fp(P),len(prims),fp(o)); return o
def ss(a,b,x):
    t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def mix(c,col,w): return c+(np.array(col,np.float32)-c)*w[:,None]

ph=((v-HO)@HR)/HS                                 # head-local
pj=(ph-HINGE)@JR+HINGE                            # jaw-local
x,y,z=ph.T
lipw=np.interp(x,[0.0,0.14,0.55,1.0,1.42,1.66,1.76],[0.30,0.325,0.29,0.215,0.14,0.07,0.0])
mouth=(ss(0.115,0.07,z)*ss(-0.115,-0.075,pj[:,2])*ss(lipw+0.012,lipw-0.028,np.abs(y))*ss(-0.04,0.10,x)*ss(1.80,1.68,x)).astype(np.float32)
tong=ss(0.022,0.006,dist(v,tongue))*(mouth>0.3)
wat=ss(0.035,0.008,dist(v,wattle))*ss(4.08,3.94,v[:,2])
casq=ss(0.040,0.0,dist(v,casque))*ss(0.56,0.70,z)
limb=ss(0.12,0.02,dist(v,legs))
headm=(ss(-0.35,0.05,x)*ss(1.35,0.9,np.abs(y))*ss(-1.5,-1.0,z)*ss(1.5,1.2,z)*ss(2.4,2.0,x)).astype(np.float32)
tree=cKDTree(SP[:,:3]); _,idx=tree.query(v,workers=2)
arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(SP[:,:3],axis=0),axis=1))]
tang=np.gradient(SP[:,:3],axis=0); tang/=np.linalg.norm(tang,axis=1,keepdims=True)
s_=(arc[idx]+np.einsum('ij,ij->i',v-SP[idx,:3],tang[idx])).astype(np.float32)
vert=np.clip((v[:,2]-SP[idx,2])/np.maximum(SP[idx,4],0.08),-1.6,1.6).astype(np.float32)
neck=ss(1.7,2.3,v[:,0])*(1-headm)
skin=(1-mouth)*(1-casq)*(1-wat*0.8)

# ---------------- displacement ----------------
warp=noise(v,1.7,3)
d=noise(v,2.6,3)*0.030+noise(v,8.0,3)*0.012
d*=1-0.8*mouth
fold=np.abs(np.sin(s_*17+warp*5+vert*1.5)); d-=0.017*(1-ss(0,0.45,fold))*neck*(1-limb)*skin
fold2=np.abs(np.sin(s_*9.5+warp*7-vert*2.5)); d-=0.014*(1-ss(0,0.3,fold2))*ss(0.45,-0.2,vert)*(1-neck)*(1-limb)*(1-headm)*ss(1.5,3.0,s_)
# joint creases on limbs
d-=0.013*(1-ss(0,0.3,np.abs(np.sin(v[:,2]*27+warp*6))))*limb*ss(1.5,0.9,v[:,2])
f1,f2,cid=worley(v,13.0); edge=ss(0.0,0.16,f2-f1); d+=(edge*(0.6+0.7*cid)-0.6)*0.0095*skin*(1-0.5*ss(-0.2,-0.7,vert))
b1,b2,bid=worley(v,6.0); dors=np.maximum(ss(0.15,0.75,vert)*(1-limb), headm*ss(0.30,0.55,z)*0.45)*skin
d+=(np.maximum(0,1-b1*1.75)**1.5)*(bid>0.45)*0.060*dors
# big keeled scutes in two rows beside the sail
keel=((np.abs(np.abs(v[:,1]-SP[idx,1])/np.maximum(SP[idx,3],0.1)-0.55)<0.2)&(vert>0.4)).astype(np.float32)
sc=np.maximum(0,1-np.abs(((s_*4.2)%1.0)-0.5)*2.6)
d+=keel*sc**2*0.026*skin*ss(0.6,2.5,s_)*(1-headm)*(1-limb)
# palate ridges, casque grain
d+=np.sin(x*62+noise(v,6,2)*3)*0.0055*mouth*ss(-0.02,0.04,z)+noise(v,19,3)*0.007*mouth
grain=noise(v*np.array([9,9,1.6],np.float32),1.6,3); d+=grain*0.0045*casq
d+=np.sin((z*1.0+x*0.45)*52+noise(v,4,2)*5)*0.006*casq
d+=noise(v,30,2)*0.0035*(1-mouth)
w1,w2,_=worley(v,17.0); d+=(np.maximum(0,1-w1*1.6)*0.016+np.sin(v[:,2]*46+noise(v,5,2)*7)*0.006)*wat
c_wat=noise(v,9,4)
v=v+n*d[:,None].astype(np.float32)
n=normals(v,f)

# ---------------- colour (linear rgb) ----------------
def seg_d(p,a,b):
    ab=b-a; t=np.clip((p-a)@ab/(ab@ab),0,1); return np.linalg.norm(p-a-t[:,None]*ab,axis=1),t
scar=np.zeros(len(v),np.float32)
wob=noise(v,7,3)*0.035
def add_scar(a,b,w=0.016):
    global scar
    dd,t=seg_d(v,a,b); wid=w*np.clip(np.sin(np.pi*t),0.05,1)
    scar=np.maximum(scar,(ss(wid*1.6,wid*0.3,np.abs(dd+wob-0.0))*1).astype(np.float32))
for k in range(3):
    o=k*0.11
    add_scar(hw((0.66+o,-0.43,0.50)),hw((0.90+o,-0.36,0.10)))
    add_scar(np.array((0.55+k*0.2,-0.80,3.75)),np.array((0.15+k*0.2,-0.84,2.95)),0.022)
scar*=(1-mouth)
v=v-n*(scar*0.020)[:,None]
n=normals(v,f)
c=np.empty((len(v),3),np.float32); c[:]=(0.060,0.050,0.043)
mott=noise(v,3.3,4); mott2=noise(v,13,3)
c=mix(c,(0.130,0.082,0.048),ss(0.55,-0.05,vert+mott*0.6))                 # umber flanks
c=mix(c,(0.022,0.021,0.022),ss(0.30,0.85,vert+mott*0.4))                  # near-black back
phase=s_*5.4+warp*4.2+vert*1.7
band=ss(0.30,0.72,np.sin(phase)+mott*0.7)*ss(-0.45,0.05,vert)*(1-headm)*(1-limb*0.6)
c=mix(c,(0.47,0.140,0.018),band*0.95)
belly=ss(-0.25,-0.80,vert+mott*0.35)*(1-limb)*(1-headm)
c=mix(c,(0.470,0.350,0.190),belly)
c=mix(c,(0.40,0.285,0.15),ss(0.30,-0.02,pj[:,2]+0.25)*headm*ss(-0.05,0.3,x))   # pale underjaw
c=mix(c,(0.075,0.052,0.040),limb*0.75)
c=mix(c,(0.20,0.135,0.085),limb*ss(0.1,0.6,mott)*0.5)
c=mix(c,(0.030,0.026,0.025),ss(1.0,0.2,v[:,2]))                            # dark feet
face=headm*ss(0.05,0.22,z)
c=mix(c,(0.042,0.035,0.033),face*0.8)
c=mix(c,(0.30,0.092,0.020),face*ss(0.25,0.75,np.sin(x*11+warp*9+z*7)+mott)*ss(0.42,0.22,z)*0.85)
eye_d=np.minimum(*[np.linalg.norm(v-e[0],axis=1) for e in EYE]).astype(np.float32)
c=mix(c,(0.012,0.010,0.010),ss(0.30,0.12,eye_d))
throatblue=ss(0.55,0.1,np.sqrt((v[:,0]-3.0)**2+(v[:,2]-3.95)**2+((v[:,1]+0.17)*1.3)**2))*(1-headm*0.7)*(1-mouth)
c=mix(c,(0.012,0.075,0.230),throatblue*0.85)
wh=np.clip((v[:,2]-3.05)/0.95,0,1)
wc=mix(np.tile(np.array((0.27,0.018,0.012),np.float32),(len(v),1)),(0.010,0.085,0.30),ss(0.22,0.55,wh+mott*0.2))
wc*=(1+noise(v,11,4)*0.9)[:,None]
wc=mix(wc,(0.035,0.012,0.020),ss(0.05,0.5,c_wat)*0.6)
c=c+(wc-c)*wat[:,None]
cc=mix(np.tile(np.array((0.23,0.155,0.072),np.float32),(len(v),1)),(0.055,0.036,0.022),ss(-0.25,0.35,grain))
cc=mix(cc,(0.45,0.33,0.16),ss(0.85,1.12,z+mott*0.1)*0.6)
c=c+(cc-c)*casq[:,None]
# scale crevices, per-scale variation
c*=(1-0.55*(1-edge)*skin)[:,None]
c*=(1+((cid-0.5)*0.55)*skin)[:,None]
c*=(1+mott2*0.45*(1-mouth*0.6))[:,None]
c=mix(c,(0.55,0.36,0.17),((bid>0.9)&(f1<0.3)).astype(np.float32)*dors*0.35)
lips=ss(0.085,0.01,np.abs(z-0.03))*headm*ss(0.05,0.12,np.abs(np.abs(y)-lipw)*0+0.12)*ss(lipw-0.03,lipw+0.02,np.abs(y))
c=mix(c,(0.028,0.018,0.016),lips*0.7)
c=mix(c,(0.27,0.135,0.105),scar*0.8)
# mouth
mc=mix(np.tile(np.array((0.150,0.024,0.024),np.float32),(len(v),1)),(0.095,0.010,0.016),ss(1.0,0.15,x+mott*0.3))
mc=mix(mc,(0.185,0.052,0.046),ss(lipw-0.095,lipw-0.04,np.abs(y))*ss(0.2,0.5,x))     # gums
mc=mix(mc,(0.190,0.032,0.050),tong.astype(np.float32))
mc=mix(mc,(0.006,0.001,0.001),ss(0.42,0.02,x))                                     # throat
mc=mix(mc,(0.050,0.008,0.014),ss(0.0,0.45,noise(v,7,4))*0.7)
mc*=(1+noise(v,24,3)*0.8)[:,None]
c=c+(mc-c)*mouth[:,None]
c=np.clip(c,0,1)

rough=np.maximum(0.55+0.10*belly-0.05*dors+mott2*0.12,0.47)
rough=rough*(1-mouth)+0.20*mouth
rough=rough*(1-wat)+0.46*wat
rough=rough*(1-casq)+0.34*casq
rough=rough*(1-lips*0.4)+0.3*lips*0.4
scal=np.clip(np.maximum(skin*(1-lips*0.5),wat*0.6),0.06,1)
sss=np.clip(mouth*0.6+wat*0.7,0,1)

out=dict(v=v,f=f,n=n,c=c,rough=rough.astype(np.float32),scal=scal.astype(np.float32),sss=sss.astype(np.float32))
print('painted',time.time()-T0)

# ---------------- hard parts ----------------
class Part:
    def __init__(s): s.v=[];s.f=[];s.c=[];s.n=0
    def add(s,v,f,c):
        s.v.append(v); s.f.append(f+s.n); s.c.append(c); s.n+=len(v)
    def get(s): return np.vstack(s.v).astype(np.float32),np.vstack(s.f).astype(np.int32),np.vstack(s.c).astype(np.float32)
def horn(base,dr,back,length,rad,curve,ns=14,nr=14,flat=0.72):
    dr=unit(dr); back=np.array(back,float); back-=dr*np.dot(back,dr); back=unit(back); side=np.cross(dr,back)
    t=np.linspace(0,1,ns)[:,None]
    axis=base+dr*(t*length)+back*(curve*length*t**2)-dr*(curve*0.25*length*t**3)
    r=rad*np.clip(1-t**1.6,0.015,1)
    a=np.linspace(0,2*np.pi,nr,endpoint=False)
    ring=np.cos(a)[None,:,None]*back+np.sin(a)[None,:,None]*side*flat
    v=(axis[:,None,:]+ring*r[:,None,:]).reshape(-1,3)
    i=np.arange(ns-1)[:,None]*nr+np.arange(nr)[None,:]; j=np.arange(ns-1)[:,None]*nr+(np.arange(nr)+1)%nr
    q=np.stack([i,j,j+nr,i+nr],-1).reshape(-1,4)
    f=np.vstack([q[:,[0,1,2]],q[:,[0,2,3]]])
    tip=len(v); v=np.vstack([v,axis[-1]+dr*length*0.01])
    last=(ns-1)*nr; f=np.vstack([f,[[last+k,last+(k+1)%nr,tip] for k in range(nr)]])
    vol=np.einsum('ij,ij->',v[f[:,0]]-base,np.cross(v[f[:,1]]-base,v[f[:,2]]-base))
    if vol<0: f=f[:,::-1]
    tt=np.r_[np.repeat(t[:,0],nr),1.0]
    return v,f,tt
TE=Part(); rng=np.random.default_rng(7)
for b,dr,back,ln,rad,cv in teeth:
    tv,tf,tt=horn(b,dr,back,ln,rad,cv)
    col=np.tile(np.array((0.20,0.10,0.028),np.float32),(len(tv),1))
    col=mix(col,(0.50,0.37,0.19),ss(0.18,0.62,tt).astype(np.float32))
    col=mix(col,(0.66,0.57,0.38),ss(0.6,1.0,tt).astype(np.float32))
    col*=(rng.uniform(0.75,1.05)*(1+noise(tv,45,3)*0.55))[:,None]
    TE.add(tv,tf,col)
CL=Part()
for b,dr,back,ln,rad,cv in claws:
    tv,tf,tt=horn(b-unit(dr)*0.045,dr,back,ln+0.045,rad,cv,ns=18,nr=16,flat=0.66)
    col=mix(np.tile(np.array((0.075,0.048,0.028),np.float32),(len(tv),1)),(0.008,0.007,0.006),ss(0.15,0.6,tt).astype(np.float32))
    col*=(1+noise(tv,35,3)*0.6)[:,None]
    CL.add(tv,tf,col)
EY=Part()
for cen,rad,gaze,upv in EYE:
    nu,nv=120,90
    g=unit(gaze); side=unit(np.cross(upv,g)); up=np.cross(g,side)
    th=np.linspace(0,np.pi,nv); ph_=np.linspace(0,2*np.pi,nu,endpoint=False)
    TH,PH=np.meshgrid(th,ph_,indexing='ij'); TH=TH.ravel(); PH=PH.ravel()
    loc=np.stack([np.sin(TH)*np.cos(PH),np.sin(TH)*np.sin(PH),np.cos(TH)],1)
    bulge=1+0.07*ss(0.75,0.0,TH)
    pv=cen+(loc[:,0:1]*side+loc[:,1:2]*up+loc[:,2:3]*g)*rad*bulge[:,None]
    i=np.arange(nv-1)[:,None]*nu+np.arange(nu)[None,:]; j=np.arange(nv-1)[:,None]*nu+(np.arange(nu)+1)%nu
    q=np.stack([i,i+nu,j+nu,j],-1).reshape(-1,4); ff=np.vstack([q[:,[0,1,2]],q[:,[0,2,3]]])
    a=loc[:,0]; b_=loc[:,1]; r=TH/0.80
    streak=noise(np.stack([np.cos(PH)*5,np.sin(PH)*5,TH*2],1),2.2,3)
    col=np.tile(np.array((0.075,0.028,0.012),np.float32),(len(pv),1))
    iris=mix(np.tile(np.array((0.95,0.56,0.035),np.float32),(len(pv),1)),(0.62,0.13,0.004),ss(0.35,0.95,r+streak*0.3).astype(np.float32))
    iris*=(1+streak*0.9)[:,None]
    iris=mix(iris,(0.03,0.012,0.004),ss(0.82,1.0,r).astype(np.float32))
    col=col+(iris-col)*ss(1.04,0.97,r).astype(np.float32)[:,None]
    pup=(a/0.095)**2+(b_/0.52)**2
    col=mix(col,(0.001,0.001,0.001),(ss(1.35,0.75,pup)*(TH<1.2)).astype(np.float32))
    EY.add(pv,ff,col)
# ---------------- sail ----------------
SA=Part(); SPN=Part()
def spine_at(xx):
    o=np.argsort(SP[:,0]); return np.interp(xx,SP[o,0],SP[o,1])
NC,NR=261,18
xs=np.linspace(2.35,-4.1,NC); u=np.linspace(0,1,NC)
roots=[]
for xx in xs:
    yy=spine_at(xx); hit=probe(B,V(xx,yy,5.9),(0,0,-1),4.0); roots.append(hit)
roots=np.array(roots)
for k in range(1,3): roots[:,k]=np.convolve(np.pad(roots[:,k],6,mode='edge'),np.ones(13)/13,mode='valid')
env=np.clip(np.sin(np.pi*np.clip(u*0.97+0.015,0,1)),0,1)**0.7*(0.50+0.50*np.exp(-((u-0.45)/0.27)**2))*0.92
PER=13
phs=(np.arange(NC)%PER)/PER; scall=1-0.24*np.sin(np.pi*phs)**0.8
hgt=env*scall
def sail_pt(i,t,side):
    r=roots[i]; h=hgt[i]
    p=r+V(-0.42*h*t**1.4,0,h*t-0.06*(1-t))
    wav=0.035*np.sin(u[i]*95)*t*(1-t)*2+0.02*np.sin(np.pi*phs[i])*np.sin(np.pi*t)
    thick=0.022*max(0,1-t)**1.5+0.0035
    return p+V(0,wav+side*thick,0)
ts_=np.linspace(0,1,NR)
for side in (-1,1):
    pv=np.array([sail_pt(i,t,side) for i in range(NC) for t in ts_])
    i=np.arange(NC-1)[:,None]*NR+np.arange(NR-1)[None,:]
    q=np.stack([i,i+NR,i+NR+1,i+1],-1).reshape(-1,4); ff=np.vstack([q[:,[0,1,2]],q[:,[0,2,3]]])
    if side>0: ff=ff[:,::-1]
    tt=np.tile(ts_,NC).astype(np.float32); uu=np.repeat(u,NR).astype(np.float32)
    col=np.tile(np.array((0.030,0.022,0.020),np.float32),(len(pv),1))
    nz=noise(pv,7,4); nz2=noise(pv*np.array([3,1,0.6],np.float32),6,3)
    col=mix(col,(0.56,0.150,0.012),ss(0.12,0.52,tt+nz*0.25).astype(np.float32))
    col=mix(col,(0.34,0.026,0.008),ss(0.55,0.82,tt+nz*0.3).astype(np.float32))
    col=mix(col,(0.030,0.010,0.008),ss(0.83,0.97,tt+nz*0.12).astype(np.float32))
    col=mix(col,(0.028,0.012,0.010),(ss(0.15,0.55,nz2)*ss(0.1,0.4,tt)*0.75).astype(np.float32))
    SA.add(pv,ff,col)
for i in range(PER//2*0,NC,PER):
    if hgt[i]<0.08: continue
    ts2=np.linspace(0,1.03,16)
    axis=np.array([(sail_pt(i,t,1)+sail_pt(i,t,-1))/2 for t in ts2])
    nr=9; a=np.linspace(0,2*np.pi,nr,endpoint=False)
    rr=(0.040*(1-ts2/1.04)**0.8+0.004)[:,None]
    ring=np.stack([np.cos(a),np.sin(a),0*a],1)
    pv=(axis[:,None,:]+ring[None]*rr[:,None,:]).reshape(-1,3)
    ii=np.arange(15)[:,None]*nr+np.arange(nr)[None,:]; jj=np.arange(15)[:,None]*nr+(np.arange(nr)+1)%nr
    q=np.stack([ii,jj,jj+nr,ii+nr],-1).reshape(-1,4); ff=np.vstack([q[:,[0,1,2]],q[:,[0,2,3]]])
    col=np.tile(np.array((0.040,0.022,0.015),np.float32),(len(pv),1))*(1+noise(pv,25,2)*0.6)[:,None]
    SPN.add(pv,ff,col)
# ---------------- saliva ----------------
SL=Part(); rng=np.random.default_rng(3)
def strand(a,b,sag,r0):
    ns,nr=40,7; t=np.linspace(0,1,ns)[:,None]
    mid=(a+b)/2+V(0,0,-sag)
    p=(1-t)**2*a+2*(1-t)*t*mid+t*t*b
    rr=r0*(0.35+2.2*(np.abs(t-0.5))**2.5*4+0.9*np.exp(-((t-0.68)/0.035)**2))
    tg=np.gradient(p,axis=0); tg/=np.linalg.norm(tg,axis=1,keepdims=True)
    s1=np.cross(tg,(0,1,0.01)); s1/=np.linalg.norm(s1,axis=1,keepdims=True); s2=np.cross(tg,s1)
    a_=np.linspace(0,2*np.pi,nr,endpoint=False)
    pv=(p[:,None,:]+(np.cos(a_)[None,:,None]*s1[:,None,:]+np.sin(a_)[None,:,None]*s2[:,None,:])*rr[:,None,:]).reshape(-1,3)
    ii=np.arange(ns-1)[:,None]*nr+np.arange(nr)[None,:]; jj=np.arange(ns-1)[:,None]*nr+(np.arange(nr)+1)%nr
    q=np.stack([ii,jj,jj+nr,ii+nr],-1).reshape(-1,4); ff=np.vstack([q[:,[0,1,2]],q[:,[0,2,3]]])
    SL.add(pv,ff,np.ones((len(pv),3))*0.8)
def tooth_pt(t,frac): return t[0]+t[1]*t[3]*frac
ups=[t for t in teeth if t[1][2]<0]; los=[t for t in teeth if t[1][2]>0]
JC=hw(HINGE)
for side_,xu,sg,r0 in [(-1,0.55,0.06,0.0075),(-1,0.95,0.14,0.0050),(1,0.75,0.09,0.0065),(-1,1.45,0.05,0.0038),(1,1.55,0.11,0.0040),(-1,0.35,0.03,0.0090)]:
    pick=lambda L_: min(L_,key=lambda t: abs(((HR.T@(t[0]-HO))/HS)[0]-xu)+ (0 if np.sign(((HR.T@(t[0]-HO))/HS)[1])==side_ else 9))
    a=tooth_pt(pick(ups),0.45)
    lows=[t for t in los if np.sign(((HR.T@(t[0]-HO))/HS)[1])==side_]
    b=min(lows,key=lambda t: abs(np.linalg.norm(t[0]-JC)-np.linalg.norm(a-JC)*0.93))
    strand(a,tooth_pt(b,0.35),sg,r0)
for name,P in [('teeth',TE),('claws',CL),('eyes',EY),('sail',SA),('spines',SPN),('saliva',SL)]:
    out[name+'_v'],out[name+'_f'],out[name+'_c']=P.get()
out['meta']=np.array([*HO,HS,GAPE],np.float32); out['HR']=HR; out['jawpivot']=hw(HINGE)
if RIG:
    body=chain([(p[:3],max(p[3],.012),max(p[4],.015)) for p in SP])+muscles
    names=sorted(GROUPS)
    out['limb_names']=np.array(names); out['limbd']=np.stack([dist(out['v'],GROUPS[k]) for k in names],1)
    out['bodyd']=dist(out['v'],body); out['wat']=wat.astype(np.float32); out['SP']=SP; out['claw_tags']=np.array(CLAW_TAGS)
np.savez(os.path.join(HERE,'model_rig.npz' if RIG else 'model.npz'),**out)
print('done',time.time()-T0)
