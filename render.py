import bpy, numpy as np, sys, math, random, argparse, os
HERE=os.path.dirname(os.path.abspath(__file__))
from mathutils import Vector
ap=argparse.ArgumentParser()
ap.add_argument('--view',default='hero'); ap.add_argument('--w',type=int,default=960); ap.add_argument('--h',type=int,default=540)
ap.add_argument('--spp',type=int,default=24); ap.add_argument('--out',default='out.png'); ap.add_argument('--clay',action='store_true'); ap.add_argument('--noenv',action='store_true')
a=ap.parse_args()
bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene
D=np.load(os.path.join(HERE,'model.npz'))

def mesh_obj(name,v,f,attrs,mat,smooth=True):
    me=bpy.data.meshes.new(name); me.vertices.add(len(v)); me.vertices.foreach_set('co',np.asarray(v,np.float32).ravel())
    me.loops.add(f.size); me.loops.foreach_set('vertex_index',np.asarray(f,np.int32).ravel())
    me.polygons.add(len(f)); me.polygons.foreach_set('loop_start',np.arange(0,f.size,3,dtype=np.int32))
    me.update(calc_edges=True)
    for k,val in attrs.items():
        if val.ndim==2:
            at=me.attributes.new(k,'FLOAT_COLOR','POINT'); at.data.foreach_set('color',np.c_[val,np.ones(len(val))].astype(np.float32).ravel())
        else:
            at=me.attributes.new(k,'FLOAT','POINT'); at.data.foreach_set('value',val.astype(np.float32))
    me.polygons.foreach_set('use_smooth',np.full(len(f),smooth))
    me.materials.append(mat); me.update()
    o=bpy.data.objects.new(name,me); sc.collection.objects.link(o); return o

class NT:
    def __init__(s,name):
        s.m=bpy.data.materials.new(name); s.m.use_nodes=True; s.t=s.m.node_tree; s.t.nodes.clear()
        s.out=s.t.nodes.new('ShaderNodeOutputMaterial')
    def n(s,typ,props=None,**inp):
        nd=s.t.nodes.new(typ)
        for k,v in (props or {}).items(): setattr(nd,k,v)
        for k,v in inp.items():
            key=int(k[1:]) if k.startswith('i') and k[1:].isdigit() else k.replace('_',' ')
            if hasattr(v,'node'): s.t.links.new(v,nd.inputs[key])
            else: nd.inputs[key].default_value=v
        return nd
    def attr(s,name,out='Fac'): return s.n('ShaderNodeAttribute',{'attribute_name':name}).outputs[out]
    def math(s,op,a,b=0.0,clamp=False): return s.n('ShaderNodeMath',{'operation':op,'use_clamp':clamp},i0=a,i1=b).outputs[0]
    def maprange(s,v,a,b,c=0.0,d=1.0): 
        nd=s.n('ShaderNodeMapRange',{'interpolation_type':'SMOOTHSTEP'},i0=v,i1=a,i2=b,i3=c,i4=d); return nd.outputs[0]
    def vmath(s,op,a,b=None,scale=None):
        nd=s.n('ShaderNodeVectorMath',{'operation':op},i0=a)
        if b is not None:
            if hasattr(b,'node'): s.t.links.new(b,nd.inputs[1])
            else: nd.inputs[1].default_value=b
        if scale is not None:
            if hasattr(scale,'node'): s.t.links.new(scale,nd.inputs['Scale'])
            else: nd.inputs['Scale'].default_value=scale
        return nd.outputs[0]
    def done(s,sh): s.t.links.new(sh,s.out.inputs['Surface']); return s.m
def bsdf(t,**k):
    nd=t.t.nodes.new('ShaderNodeBsdfPrincipled')
    for key,v in k.items():
        key=key.replace('_',' ')
        if hasattr(v,'node'): t.t.links.new(v,nd.inputs[key])
        else: nd.inputs[key].default_value=v
    return nd

def skin_mat():
    t=NT('skin')
    co=t.n('ShaderNodeTexCoord').outputs['Object']
    wn=t.n('ShaderNodeTexNoise',Vector=co,Scale=9.0,Detail=2.0).outputs['Color']
    wco=t.vmath('ADD',co,t.vmath('SCALE',t.vmath('SUBTRACT',wn,(0.5,0.5,0.5)),scale=0.045))
    v1=t.n('ShaderNodeTexVoronoi',{'feature':'DISTANCE_TO_EDGE'},Vector=wco,Scale=27.0).outputs['Distance']
    v2=t.n('ShaderNodeTexVoronoi',{'feature':'DISTANCE_TO_EDGE'},Vector=wco,Scale=68.0).outputs['Distance']
    m1=t.maprange(v1,0.0,0.16); m2=t.maprange(v2,0.0,0.2)
    scal=t.attr('scal')
    height=t.math('ADD',t.math('MULTIPLY',m1,0.72),t.math('MULTIPLY',m2,0.28))
    pores=t.n('ShaderNodeTexNoise',Vector=co,Scale=60.0,Detail=3.0).outputs['Fac']
    height=t.math('ADD',t.math('MULTIPLY',height,scal),t.math('MULTIPLY',pores,0.35))
    bump=t.n('ShaderNodeBump',Height=height,Strength=0.85,Distance=0.016).outputs['Normal']
    dark=t.math('SUBTRACT',1.0,t.math('MULTIPLY',t.math('SUBTRACT',1.0,m1),t.math('MULTIPLY',scal,0.55)))
    col=t.vmath('SCALE',t.attr('col','Color'),scale=dark)
    if a.clay: col=(0.35,0.33,0.31,1)
    rough=t.attr('rough')
    coat=t.maprange(rough,0.22,0.40,0.45,0.0)
    p=bsdf(t,Base_Color=col,Roughness=rough,Normal=bump,Subsurface_Weight=t.attr('sss'),Subsurface_Scale=0.05,Coat_Weight=coat,Coat_Roughness=0.06,Specular_IOR_Level=0.45)
    return t.done(p.outputs[0])
def simple(name,rough,coat=0.0,sss=0.0,bumpS=0.0,bscale=40,spec=0.5):
    t=NT(name); col=t.attr('col','Color')
    k=dict(Base_Color=col,Roughness=rough,Coat_Weight=coat,Coat_Roughness=0.02,Subsurface_Weight=sss,Subsurface_Scale=0.02,Specular_IOR_Level=spec)
    if bumpS>0:
        co=t.n('ShaderNodeTexCoord').outputs['Object']
        nz=t.n('ShaderNodeTexNoise',Vector=co,Scale=bscale,Detail=4.0).outputs['Fac']
        k['Normal']=t.n('ShaderNodeBump',Height=nz,Strength=bumpS,Distance=0.02).outputs['Normal']
    return t.done(bsdf(t,**k).outputs[0])
def sail_mat():
    t=NT('sail'); col=t.attr('col','Color')
    co=t.n('ShaderNodeTexCoord').outputs['Object']
    v=t.n('ShaderNodeTexVoronoi',{'feature':'DISTANCE_TO_EDGE'},Vector=co,Scale=22.0).outputs['Distance']
    bump=t.n('ShaderNodeBump',Height=t.maprange(v,0.0,0.15),Strength=0.6,Distance=0.012).outputs['Normal']
    p=bsdf(t,Base_Color=col,Roughness=0.42,Normal=bump)
    tr=t.n('ShaderNodeBsdfTranslucent',Color=t.vmath('SCALE',col,scale=1.6),Normal=bump).outputs[0]
    mx=t.n('ShaderNodeMixShader',i0=0.42,i1=p.outputs[0],i2=tr).outputs[0]
    return t.done(mx)
def saliva_mat():
    t=NT('saliva')
    p=bsdf(t,Base_Color=(0.9,0.85,0.75,1),Roughness=0.03,Transmission_Weight=1.0,IOR=1.34,Alpha=0.75,Emission_Color=(0.5,0.45,0.4,1),Emission_Strength=0.02)
    return t.done(p.outputs[0])

mesh_obj('skin',D['v'],D['f'],{'col':D['c'],'rough':D['rough'],'scal':D['scal'],'sss':D['sss']},skin_mat())
mats={'teeth':simple('teeth',0.24,coat=0.3,sss=0.25,bumpS=0.15,bscale=25),
 'claws':simple('claws',0.27,coat=0.15,bumpS=0.25,bscale=18),
 'eyes':simple('eyes',0.06,coat=1.0,spec=0.6),
 'sail':sail_mat(),'spines':simple('spines',0.45,bumpS=0.4),'saliva':saliva_mat()}
for k,m in mats.items():
    if k=='saliva' and a.clay: continue
    mesh_obj(k,D[k+'_v'],D[k+'_f'],{'col':D[k+'_c']},m)

# ---------------- environment ----------------
random.seed(5); rng=np.random.default_rng(5)
FOG=(0.030,0.055,0.062)
def fogged(name,color,rough,bumpS=0.3,bscale=6,near=14,far=48,transl=0.0,color2=None,cscale=1.5,rough2=None):
    t=NT(name); co=t.n('ShaderNodeNewGeometry').outputs['Position']
    nz=t.n('ShaderNodeTexNoise',Vector=co,Scale=cscale,Detail=6.0,Roughness=0.62).outputs['Fac']
    f=t.maprange(nz,0.38,0.64)
    c1=t.n('ShaderNodeMix',{'data_type':'RGBA'},i0=f,i6=(*color,1),i7=(*(color2 or color),1)).outputs[2]
    bn=t.n('ShaderNodeTexNoise',Vector=co,Scale=bscale,Detail=5.0).outputs['Fac']
    bump=t.n('ShaderNodeBump',Height=bn,Strength=bumpS,Distance=0.12).outputs['Normal']
    r=rough if rough2 is None else t.maprange(nz,0.40,0.52,rough2,rough)
    p=bsdf(t,Base_Color=c1,Roughness=r,Normal=bump).outputs[0]
    if transl>0:
        tr=t.n('ShaderNodeBsdfTranslucent',Color=c1).outputs[0]
        p=t.n('ShaderNodeMixShader',i0=transl,i1=p,i2=tr).outputs[0]
    cam=t.n('ShaderNodeCameraData').outputs['View Distance']
    fac=t.maprange(cam,near,far)
    em=t.n('ShaderNodeEmission',Color=(*FOG,1),Strength=1.0).outputs[0]
    return t.done(t.n('ShaderNodeMixShader',i0=fac,i1=p,i2=em).outputs[0])
def raw_obj(name,v,f,mat,smooth=True,link=True):
    o=mesh_obj(name,np.array(v,np.float32),np.array(f,np.int32),{},mat,smooth)
    if not link: sc.collection.objects.unlink(o)
    return o
def environment():
    from mathutils import noise as mn
    gmat=fogged('ground',(0.016,0.011,0.007),0.85,0.8,9,color2=(0.040,0.030,0.016),cscale=0.7,rough2=0.07)
    N=300; L=70
    lin=np.linspace(-1,1,N); g=np.sign(lin)*np.abs(lin)**1.6*L
    X,Y=np.meshgrid(g,g,indexing='ij')
    Z=np.array([mn.fractal(Vector((x*0.45,y*0.45,0.3)),0.6,2.0,5)*0.13+mn.noise(Vector((x*0.11,y*0.11,4)))*0.25-0.04 for x,y in zip(X.ravel(),Y.ravel())])
    flat=np.clip((np.hypot(X.ravel()/8.0,Y.ravel()/3.0)-0.5),0,1)
    Z=Z*(0.25+0.75*flat)-0.01
    v=np.c_[X.ravel(),Y.ravel(),Z]
    i=(np.arange(N-1)[:,None]*N+np.arange(N-1)[None,:]).ravel()
    f=np.vstack([np.c_[i,i+N,i+N+1],np.c_[i,i+N+1,i+1]])
    raw_obj('ground',v,f,gmat)
    # fern prototypes
    leafm=fogged('leaf',(0.010,0.040,0.010),0.42,0.2,20,color2=(0.050,0.110,0.020),cscale=2.3,transl=0.35)
    protos=[]
    for k in range(4):
        V_=[];F_=[]
        def tri(p,q,r):
            n=len(V_); V_.extend([p,q,r]); F_.append((n,n+1,n+2))
        nfr=rng.integers(8,13)
        for j in range(nfr):
            az=j/nfr*6.283+rng.uniform(-.3,.3); ln=rng.uniform(0.8,1.5); lift=rng.uniform(0.6,1.35)
            d=np.array((math.cos(az),math.sin(az),0)); side=np.array((-d[1],d[0],0))
            def P(t): return d*ln*t*math.cos(lift*(1-t*0.6))+np.array((0,0,ln*(math.sin(lift)*t-0.62*t*t)))
            M=22
            for m in range(1,M):
                t=m/M; p=P(t); q=P(t+1/M); ll=0.24*ln*math.sin(math.pi*min(t*0.9+0.08,1))
                tg=q-p; tg/=np.linalg.norm(tg)
                for s in (-1,1):
                    tip=p+side*s*ll+tg*ll*0.55-np.array((0,0,ll*0.28))
                    mid=p+side*s*ll*0.5+tg*(ll*0.42)
                    tri(p,mid,tip); tri(p,tip,p+side*s*ll*0.45-tg*0.005+np.array((0,0,-0.01)))
                tri(p+side*0.008,q,p-side*0.008)
        protos.append(raw_obj(f'fern{k}',V_,F_,leafm,False,False))
    def inst(proto,loc,rot,scale):
        o=bpy.data.objects.new('i',proto.data); o.location=loc; o.rotation_euler=rot; o.scale=(scale,)*3 if np.isscalar(scale) else scale; sc.collection.objects.link(o); return o
    camline=[(np.array((2.5,-1.5)),np.array((10.5,-12.5)))]
    n=0
    while n<900:
        x=rng.uniform(-28,16); y=rng.uniform(-16,30)
        if abs(x+0.3)<6.8 and -2.6<y<2.4: continue
        p=np.array((x,y)); a0,b0=camline[0]; t=np.clip(np.dot(p-a0,b0-a0)/np.dot(b0-a0,b0-a0),0,1.3)
        dd=np.linalg.norm(p-(a0+t*(b0-a0)))
        if dd<2.6 and y<1: continue
        s=rng.uniform(0.55,1.35)*(1.5 if (y>7 or x<-9) else 1.0)
        if x>0 and y<0: s*=0.6
        inst(protos[rng.integers(4)],(x,y,-0.05),(rng.uniform(-.12,.12),rng.uniform(-.12,.12),rng.uniform(0,6.28)),s); n+=1
    # foreground framing fronds
    for loc,s in [((3.0,-8.0,-0.25),1.25),((3.9,-8.9,-0.2),1.0),((8.0,-4.6,-0.3),1.15),((7.3,-3.6,-0.2),0.9),((2.2,-6.8,-0.45),0.9)]:
        inst(protos[rng.integers(4)],loc,(0,0,rng.uniform(0,6.28)),s)
    # trunks
    bark=fogged('bark',(0.012,0.009,0.007),0.9,1.0,5,near=13,far=52,color2=(0.040,0.032,0.022),cscale=2.0)
    trunks=[]
    for k in range(3):
        ns,nr=90,48; V_=[]
        for i in range(ns):
            z=i/(ns-1)*26; r=0.55*(1-z/45)+0.9*math.exp(-z*1.6)
            for j in range(nr):
                th=j/nr*6.283
                rr=r*(1+0.16*mn.noise(Vector((math.cos(th)*4+k*9,math.sin(th)*4,z*0.35)))+0.07*mn.noise(Vector((math.cos(th)*13,math.sin(th)*13,z*1.7)))+0.25*math.exp(-z*2)*math.sin(th*5+k))
                V_.append((rr*math.cos(th),rr*math.sin(th),z))
        F_=[]
        for i in range(ns-1):
            for j in range(nr):
                p=i*nr+j; q=i*nr+(j+1)%nr; F_+=[(p,q,q+nr),(p,q+nr,p+nr)]
        trunks.append(raw_obj(f'trunk{k}',V_,F_,bark,True,False))
    n=0
    while n<150:
        x=rng.uniform(-55,12); y=rng.uniform(5.0,55)
        if x>-9 and y<8: continue
        inst(trunks[rng.integers(3)],(x,y,-0.3),(rng.uniform(-.05,.05),rng.uniform(-.05,.05),rng.uniform(0,6.28)),(s:=rng.uniform(0.45,1.25),s,rng.uniform(0.8,1.3))); n+=1
    for x,y,s in [(-14,-6,1.1),(-22,2,1.3),(-17,9,0.8),(-30,-10,1.2),(-11,13,1.0)]:
        inst(trunks[rng.integers(3)],(x,y,-0.3),(0,0,rng.uniform(0,6.28)),(s,s,1.1))
    vine=fogged('vine',(0.012,0.022,0.008),0.6,0.4,12,near=12,far=44,color2=(0.035,0.055,0.014),cscale=3)
    def tube_obj(name,pts,rad,mat):
        cu=bpy.data.curves.new(name,'CURVE'); cu.dimensions='3D'; cu.bevel_depth=rad; cu.bevel_resolution=2
        sp=cu.splines.new('POLY'); sp.points.add(len(pts)-1)
        for i,p in enumerate(pts): sp.points[i].co=(*p,1)
        cu.materials.append(mat); o=bpy.data.objects.new(name,cu); sc.collection.objects.link(o); return o
    for i in range(46):
        x=rng.uniform(-30,4); y=rng.uniform(5,20); sag=rng.uniform(1.5,6); x2=x+rng.uniform(-6,6); z=rng.uniform(7,11)
        pts=[(x+(x2-x)*t,y+math.sin(t*5+i)*0.3,z-sag*4*t*(1-t)+math.sin(t*17+i)*0.08) for t in np.linspace(0,1,30)]
        tube_obj('v',pts,rng.uniform(0.015,0.06),vine)
        for t in range(3,28,3):
            if rng.random()<0.35: inst(protos[rng.integers(4)],pts[t],(math.pi+rng.uniform(-.5,.5),rng.uniform(-.5,.5),rng.uniform(0,6.28)),rng.uniform(0.35,0.8))
    # rocks
    rock=fogged('rock',(0.020,0.020,0.018),0.6,0.9,7,color2=(0.055,0.055,0.045),cscale=3)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4,radius=1)
    pr=bpy.context.object
    for vv in pr.data.vertices:
        d=vv.co.normalized(); vv.co=d*(1+0.22*mn.fractal(d*1.3,0.9,2.0,3))
    pr.data.materials.clear(); pr.data.materials.append(rock)
    pr.data.polygons.foreach_set('use_smooth',[True]*len(pr.data.polygons))
    sc.collection.objects.unlink(pr)
    for i in range(130):
        x=rng.uniform(-20,14); y=rng.uniform(-12,12)
        s=rng.uniform(0.03,0.16)
        if i<9: s=rng.uniform(0.35,0.8); x,y=rng.uniform(-10,2),rng.uniform(3.0,9)
        inst(pr,(x,y,s*0.2),(rng.uniform(0,3),rng.uniform(0,3),rng.uniform(0,6)),(s,s*rng.uniform(.7,1.3),s*0.6))
def mist():
    for k,(yy,dens,hh,col) in enumerate([(4.2,0.22,3.2,(0.075,0.13,0.14)),(9.0,0.40,6.0,(0.065,0.12,0.135)),(19.0,0.50,11.0,(0.055,0.10,0.12))]):
        t=NT(f'mist{k}'); pos=t.n('ShaderNodeNewGeometry').outputs['Position']
        nz=t.n('ShaderNodeTexNoise',Vector=t.vmath('MULTIPLY',pos,(0.22,0.22,0.55)),Scale=1.0,Detail=6.0,Roughness=0.6).outputs['Fac']
        z=t.n('ShaderNodeSeparateXYZ',Vector=pos).outputs['Z']
        fac=t.math('MULTIPLY',t.math('MULTIPLY',t.maprange(nz,0.36,0.70),t.maprange(z,0.1,hh,1.0,0.0)),dens*1.6,True)
        em=t.n('ShaderNodeEmission',Color=(*col,1),Strength=1.0).outputs[0]
        tr=t.n('ShaderNodeBsdfTransparent').outputs[0]
        m=t.done(t.n('ShaderNodeMixShader',i0=fac,i1=tr,i2=em).outputs[0])
        o=raw_obj(f'mist{k}',[(-50,yy,-0.3),(40,yy,-0.3),(40,yy,hh),(-50,yy,hh)],[(0,1,2),(0,2,3)],m,False)
        o.visible_shadow=False; o.visible_diffuse=False; o.visible_glossy=False
if not (a.noenv or a.clay): environment(); mist()

# ---------------- world, lights, camera ----------------
w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; nt=w.node_tree
bg=nt.nodes['Background']
tc=nt.nodes.new('ShaderNodeTexCoord'); sep=nt.nodes.new('ShaderNodeSeparateXYZ'); nt.links.new(tc.outputs['Generated'],sep.inputs[0])
ramp=nt.nodes.new('ShaderNodeValToRGB'); el=ramp.color_ramp.elements
el[0].position=0.0; el[0].color=(*FOG,1); el[1].position=0.55; el[1].color=(0.008,0.014,0.024,1)
e=ramp.color_ramp.elements.new(0.16); e.color=(0.055,0.095,0.105,1)
nt.links.new(sep.outputs['Z'],ramp.inputs[0])
# broken storm cloud
nz=nt.nodes.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value=3.0; nz.inputs['Detail'].default_value=8; nt.links.new(tc.outputs['Generated'],nz.inputs['Vector'])
mr=nt.nodes.new('ShaderNodeMapRange'); mr.inputs[1].default_value=0.42; mr.inputs[2].default_value=0.68; mr.inputs[3].default_value=0.7; mr.inputs[4].default_value=1.9
nt.links.new(nz.outputs['Fac'],mr.inputs[0])
mul=nt.nodes.new('ShaderNodeVectorMath'); mul.operation='SCALE'; nt.links.new(ramp.outputs[0],mul.inputs[0]); nt.links.new(mr.outputs[0],mul.inputs['Scale'])
nt.links.new(mul.outputs[0],bg.inputs['Color'])
bg.inputs['Strength'].default_value=1.0
if a.clay: nt.links.remove(bg.inputs['Color'].links[0]); bg.inputs['Color'].default_value=(0.25,0.27,0.3,1)
def sun(dirfrom,col,strength,angle=3):
    l=bpy.data.lights.new('s','SUN'); l.color=col; l.energy=strength; l.angle=math.radians(angle)
    o=bpy.data.objects.new('s',l); sc.collection.objects.link(o); o.rotation_euler=Vector(dirfrom).to_track_quat('Z','Y').to_euler(); return o
def area(pos,target,col,power,size):
    l=bpy.data.lights.new('a','AREA'); l.color=col; l.energy=power; l.size=size
    o=bpy.data.objects.new('a',l); sc.collection.objects.link(o); o.location=pos; o.rotation_euler=(Vector(pos)-Vector(target)).to_track_quat('Z','Y').to_euler(); return o
sun((0.85,0.05,0.62),(1.0,0.76,0.52),3.6,6)          # warm key from ahead
sun((-0.45,0.75,0.55),(0.40,0.66,1.0),3.8,3)          # cool rim
sun((-0.3,-0.5,0.9),(0.55,0.70,0.85),0.6,30)
area((7.5,-6.0,4.5),(2.5,0,3.5),(0.80,0.88,1.0),260,4.0)
area((6.8,-2.6,0.35),(4.0,-0.4,3.4),(1.0,0.48,0.18),170,0.8)   # low warm glow
area((-3,6,7),(0,0,4),(0.45,0.75,1.0),900,3.0)
area((6.4,-5.4,5.6),(4.2,-0.6,4.4),(1.0,0.90,0.76),130,1.2)          # face key
area((2.0,-7.5,2.2),(0,0,2.8),(0.70,0.80,0.95),170,5.0)

cam=bpy.data.cameras.new('c'); co=bpy.data.objects.new('c',cam); sc.collection.objects.link(co); sc.camera=co
VIEWS={'hero':((10.5,-12.5,1.5),(0.35,0.0,3.3),48,(4.2,-0.9,4.3),0.55),
       'head':((9.1,-5.3,3.6),(4.05,-0.55,4.45),66,(4.6,-0.9,4.5),0.45),
       'side':((-0.5,-22,3.0),(-0.5,0,2.9),62,None,0),
       'front':((16,-2.2,3.0),(0,-0.3,3.0),70,None,0),
       'top3q':((9,-11,7),(0,0,2.6),55,None,0)}
pos,tgt,lens,foc,fstop=VIEWS[a.view]
co.location=pos; co.rotation_euler=(Vector(pos)-Vector(tgt)).to_track_quat('Z','Y').to_euler(); cam.lens=lens
if foc and not a.clay:
    cam.dof.use_dof=True; cam.dof.focus_distance=(Vector(pos)-Vector(foc)).length; cam.dof.aperture_fstop=fstop
r=sc.render; r.engine='CYCLES'; r.resolution_x=a.w; r.resolution_y=a.h; r.filepath=a.out
cy=sc.cycles; cy.samples=a.spp; cy.use_adaptive_sampling=True; cy.adaptive_threshold=0.02; cy.use_denoising=True
cy.max_bounces=6; cy.diffuse_bounces=3; cy.glossy_bounces=3; cy.transparent_max_bounces=8; cy.transmission_bounces=6
sc.view_settings.view_transform='AgX'
try: sc.view_settings.look='AgX - Medium High Contrast'
except Exception as ex: print(ex)
sc.view_settings.exposure=0.15
bpy.ops.render.render(write_still=True)
