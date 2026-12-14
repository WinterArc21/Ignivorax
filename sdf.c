#include <math.h>
#include <stdlib.h>
typedef struct { int nx,ny,nz; float x0,y0,z0,h; } Grid;
static inline float smin(float a,float b,float k){ if(k<=0) return a<b?a:b; float t=fmaxf(k-fabsf(a-b),0)/k; return fminf(a,b)-t*t*k*0.25f; }
/* prim: 16 floats. type, then
   0 tube: a(3) b(3) wa ha wb hb up(3)
   1 ellipsoid / 2 box: c(3) r(3) ax(3) ay(3)  (az = ax x ay) */
static void bounds(const float*p,float*lo,float*hi){
  if(p[0]==0){ float r=fmaxf(fmaxf(p[7],p[8]),fmaxf(p[9],p[10]));
    for(int i=0;i<3;i++){lo[i]=fminf(p[1+i],p[4+i])-r; hi[i]=fmaxf(p[1+i],p[4+i])+r;} }
  else { float r=sqrtf(p[4]*p[4]+p[5]*p[5]+p[6]*p[6]); if(p[0]==1) r=fmaxf(p[4],fmaxf(p[5],p[6]));
    for(int i=0;i<3;i++){lo[i]=p[1+i]-r; hi[i]=p[1+i]+r;} }
}
static float eval(const float*p,float x,float y,float z){
  if(p[0]==0){
    float ax=p[1],ay=p[2],az=p[3], dx=p[4]-ax,dy=p[5]-ay,dz=p[6]-az;
    float len=sqrtf(dx*dx+dy*dy+dz*dz); if(len<1e-6f) len=1e-6f; dx/=len;dy/=len;dz/=len;
    float qx=x-ax,qy=y-ay,qz=z-az; float t=qx*dx+qy*dy+qz*dz; float tc=t<0?0:(t>len?len:t); float u=tc/len;
    float w=p[7]+(p[9]-p[7])*u, hh=p[8]+(p[10]-p[8])*u;
    float ux=p[11],uy=p[12],uz=p[13]; float d=ux*dx+uy*dy+uz*dz; ux-=d*dx;uy-=d*dy;uz-=d*dz;
    float ul=sqrtf(ux*ux+uy*uy+uz*uz); ux/=ul;uy/=ul;uz/=ul;
    float sx=dy*uz-dz*uy, sy=dz*ux-dx*uz, sz=dx*uy-dy*ux;
    float rx=qx-dx*tc, ry=qy-dy*tc, rz=qz-dz*tc;
    float lat=rx*sx+ry*sy+rz*sz, ver=rx*ux+ry*uy+rz*uz, ov=t-tc; float m=fminf(w,hh);
    float k=sqrtf((lat/w)*(lat/w)+(ver/hh)*(ver/hh)+(ov/m)*(ov/m));
    float k2=sqrtf((lat/(w*w))*(lat/(w*w))+(ver/(hh*hh))*(ver/(hh*hh))+(ov/(m*m))*(ov/(m*m)));
    return k2>1e-6f ? k*(k-1.f)/k2 : -m;
  }
  float qx=x-p[1],qy=y-p[2],qz=z-p[3];
  float azx=p[8]*p[12]-p[9]*p[11], azy=p[9]*p[10]-p[7]*p[12], azz=p[7]*p[11]-p[8]*p[10];
  float lx=qx*p[7]+qy*p[8]+qz*p[9], ly=qx*p[10]+qy*p[11]+qz*p[12], lz=qx*azx+qy*azy+qz*azz;
  if(p[0]==1){ float a=lx/p[4],b=ly/p[5],c=lz/p[6]; float k0=sqrtf(a*a+b*b+c*c);
    a/=p[4];b/=p[5];c/=p[6]; float k1=sqrtf(a*a+b*b+c*c); return k1>1e-6f? k0*(k0-1.f)/k1 : -fminf(p[4],fminf(p[5],p[6])); }
  float a=fabsf(lx)-p[4],b=fabsf(ly)-p[5],c=fabsf(lz)-p[6];
  float ox=fmaxf(a,0),oy=fmaxf(b,0),oz=fmaxf(c,0);
  return sqrtf(ox*ox+oy*oy+oz*oz)+fminf(fmaxf(a,fmaxf(b,c)),0);
}
/* op 0: smooth union, 1: smooth subtract. A chain is the hard min of its prims. */
void apply(float*F,const Grid*g,const float*P,int n,float k,int op){
  float LO[3]={1e9,1e9,1e9},HI[3]={-1e9,-1e9,-1e9};
  float m=k+4*g->h;
  for(int i=0;i<n;i++){float lo[3],hi[3];bounds(P+16*i,lo,hi);for(int j=0;j<3;j++){LO[j]=fminf(LO[j],lo[j]-m);HI[j]=fmaxf(HI[j],hi[j]+m);}}
  float o[3]={g->x0,g->y0,g->z0}; int N[3]={g->nx,g->ny,g->nz}, I0[3],I1[3];
  for(int j=0;j<3;j++){I0[j]=(int)floorf((LO[j]-o[j])/g->h); I1[j]=(int)ceilf((HI[j]-o[j])/g->h); if(I0[j]<0)I0[j]=0; if(I1[j]>N[j]-1)I1[j]=N[j]-1; if(I1[j]<I0[j]) return;}
  int sx=I1[0]-I0[0]+1, sy=I1[1]-I0[1]+1, sz=I1[2]-I0[2]+1;
  float*T=malloc(sizeof(float)*(size_t)sx*sy*sz); for(size_t i=0;i<(size_t)sx*sy*sz;i++)T[i]=10.f;
  for(int i=0;i<n;i++){ const float*p=P+16*i; float lo[3],hi[3];bounds(p,lo,hi); int a[3],b[3];
    for(int j=0;j<3;j++){a[j]=(int)floorf((lo[j]-m-o[j])/g->h); b[j]=(int)ceilf((hi[j]+m-o[j])/g->h); if(a[j]<I0[j])a[j]=I0[j]; if(b[j]>I1[j])b[j]=I1[j];}
    #pragma omp parallel for
    for(int x=a[0];x<=b[0];x++) for(int y=a[1];y<=b[1];y++){ float*row=T+((size_t)(x-I0[0])*sy+(y-I0[1]))*sz - I0[2];
      for(int z=a[2];z<=b[2];z++){ float d=eval(p,o[0]+x*g->h,o[1]+y*g->h,o[2]+z*g->h); if(d<row[z]) row[z]=d; } } }
  #pragma omp parallel for
  for(int x=I0[0];x<=I1[0];x++) for(int y=I0[1];y<=I1[1];y++){ float*row=T+((size_t)(x-I0[0])*sy+(y-I0[1]))*sz - I0[2];
    float*f=F+((size_t)x*g->ny+y)*g->nz;
    for(int z=I0[2];z<=I1[2];z++){ if(row[z]>=9.f) continue; f[z]= op==0? smin(f[z],row[z],k) : -smin(-f[z],row[z],k); } }
  free(T);
}
void combine(float*A,const float*B,size_t n,float k){
  #pragma omp parallel for
  for(size_t i=0;i<n;i++) A[i]=smin(A[i],B[i],k);
}
/* distance from arbitrary points to a chain */
void query(const float*pts,int np,const float*P,int n,float*out){
  #pragma omp parallel for
  for(int i=0;i<np;i++){float d=10.f; for(int j=0;j<n;j++){float v=eval(P+16*j,pts[3*i],pts[3*i+1],pts[3*i+2]); if(v<d)d=v;} out[i]=d;}
}
static inline void hsh(int x,int y,int z,float*o){ unsigned h=(unsigned)x*73856093u^(unsigned)y*19349663u^(unsigned)z*83492791u;
  for(int i=0;i<3;i++){h^=h>>13;h*=0x5bd1e995u;h^=h>>15; o[i]=(h&0xffffff)/16777216.f;} }
/* worley F1,F2,cell-id */
void worley(const float*pts,int np,float freq,float*f1,float*f2,float*id){
  #pragma omp parallel for
  for(int i=0;i<np;i++){ float x=pts[3*i]*freq,y=pts[3*i+1]*freq,z=pts[3*i+2]*freq; int X=floorf(x),Y=floorf(y),Z=floorf(z); float a=9,b=9,c=0;
    for(int dx=-1;dx<=1;dx++)for(int dy=-1;dy<=1;dy++)for(int dz=-1;dz<=1;dz++){float r[3];hsh(X+dx,Y+dy,Z+dz,r);
      float ex=X+dx+r[0]-x,ey=Y+dy+r[1]-y,ez=Z+dz+r[2]-z; float d=ex*ex+ey*ey+ez*ez; if(d<a){b=a;a=d;c=r[2];} else if(d<b)b=d;}
    f1[i]=sqrtf(a);f2[i]=sqrtf(b);id[i]=c; }
}
void vnoise(const float*pts,int np,float freq,int oct,float*out){
  #pragma omp parallel for
  for(int i=0;i<np;i++){ float s=0,amp=0.5f,f=freq;
    for(int o=0;o<oct;o++){ float x=pts[3*i]*f+o*17.3f,y=pts[3*i+1]*f,z=pts[3*i+2]*f; int X=floorf(x),Y=floorf(y),Z=floorf(z); float u=x-X,v=y-Y,w=z-Z;
      u=u*u*(3-2*u);v=v*v*(3-2*v);w=w*w*(3-2*w); float c[8]; for(int k=0;k<8;k++){float r[3];hsh(X+(k&1),Y+((k>>1)&1),Z+((k>>2)&1),r);c[k]=r[0];}
      float x0=c[0]+(c[1]-c[0])*u,x1=c[2]+(c[3]-c[2])*u,x2=c[4]+(c[5]-c[4])*u,x3=c[6]+(c[7]-c[6])*u;
      float y0=x0+(x1-x0)*v,y1=x2+(x3-x2)*v; s+=amp*((y0+(y1-y0)*w)*2-1); amp*=0.5f; f*=2.03f; }
    out[i]=s; }
}
