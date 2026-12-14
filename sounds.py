"""Synthesises the Ignivorax's voice, footfalls and rain from scratch -> web/*.mp3"""
import numpy as np, subprocess, os, wave
from scipy.signal import lfilter, butter, sosfilt, fftconvolve
os.chdir(os.path.dirname(os.path.abspath(__file__))); os.makedirs('web',exist_ok=True)
SR=44100; rng=np.random.default_rng(21)
def env(t,pts): x,y=zip(*pts); return np.interp(t,x,y)
def smooth_noise(n,hz):
    k=max(2,int(n/SR*hz)+2); return np.interp(np.linspace(0,k-1,n),np.arange(k),rng.standard_normal(k))
def resonator(x,freqs,bw):
    """time-varying two-pole resonator, processed in short blocks"""
    out=np.zeros_like(x); zi=np.zeros(2); B=256
    for i in range(0,len(x),B):
        f=freqs[i]; r=np.exp(-np.pi*bw/SR); a=[1,-2*r*np.cos(2*np.pi*f/SR),r*r]; b=[(1-r*r)*0.5,0,-(1-r*r)*0.5]
        out[i:i+B],zi=lfilter(b,a,x[i:i+B],zi=zi)
    return out
def filt(x,kind,f): return sosfilt(butter(4,f,kind,fs=SR,output='sos'),x)
def save(name,x,peak=0.95):
    x=x/np.abs(x).max()*peak; fade=int(SR*0.01); x[:fade]*=np.linspace(0,1,fade); x[-fade:]*=np.linspace(1,0,fade)
    with wave.open(name+'.wav','wb') as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((x*32767).astype(np.int16).tobytes())
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',name+'.wav','-b:a','160k',f'web/{name}.mp3'],check=True); os.remove(name+'.wav')
    return x

# ---------------- roar ----------------
dur=3.3; n=int(dur*SR); t=np.arange(n)/SR
f0=env(t,[(0,48),(0.25,88),(0.55,112),(1.3,96),(2.2,74),(3.3,38)])
f0=f0*(1+0.085*smooth_noise(n,38)+0.05*smooth_noise(n,130))      # rough, unstable throat
ph=np.cumsum(f0)/SR
def pulses(ph,open_=0.58):
    p=ph%1; return np.where(p<open_,0.5*(1-np.cos(np.pi*p/(open_*0.7))),0)*(p<open_*0.7)+np.where((p>=open_*0.7)&(p<open_),np.cos(np.pi*(p-open_*0.7)/(open_*0.6)),0)
src=np.diff(pulses(ph),prepend=0)*60
src+=np.diff(pulses(ph*0.5+0.13),prepend=0)*48*env(t,[(0,.3),(1,.75),(3.3,.5)])     # subharmonic growl
src+=np.diff(pulses(ph*1.507),prepend=0)*22*env(t,[(0,0),(.5,1),(2,.6),(3.3,0)])    # second voice, clashing
src*=1+0.55*np.sin(2*np.pi*np.cumsum(27+5*smooth_noise(n,3))/SR)
breath=filt(rng.standard_normal(n),'bandpass',[180,4200])*(0.55+0.45*pulses(ph))
src=src+breath*env(t,[(0,0.55),(0.3,0.22),(2.0,0.22),(3.3,0.7)])
open_=env(t,[(0,0.35),(0.45,1.0),(1.9,0.85),(3.3,0.3)])                            # jaw shapes the formants
v=(resonator(src,150+190*open_,90)*1.5+resonator(src,420+420*open_,150)*1.2+resonator(src,900+700*open_,260)*0.75
   +resonator(src,1900+800*open_,500)*0.45+resonator(src,3200+500*open_,900)*0.20)
v=np.tanh(v/np.std(v)*0.75)
# tearing screech on the attack
fs=env(t,[(0,420),(0.35,930),(1.0,760),(1.8,610),(3.3,300)])*(1+0.05*smooth_noise(n,55))
sc=np.tanh(1.6*np.sin(2*np.pi*np.cumsum(fs)/SR+1.1*np.sin(2*np.pi*np.cumsum(fs*0.49)/SR)))
v+=filt(sc,'bandpass',[500,3600])*env(t,[(0,0),(0.3,0.30),(1.1,0.20),(2.0,0.07),(3.3,0)])
rumble=np.sin(2*np.pi*np.cumsum(f0*0.5)/SR)+0.6*np.sin(2*np.pi*np.cumsum(f0*0.25+8)/SR)+filt(rng.standard_normal(n),'lowpass',90)*4
v+=rumble*0.34
v*=env(t,[(0,0),(0.06,0.45),(0.38,1.0),(1.5,0.95),(2.3,0.62),(3.3,0)])
# echo through the trees
ni=int(1.6*SR); ti=np.arange(ni)/SR; ir=filt(rng.standard_normal(ni),'lowpass',2600)*np.exp(-ti*4.2); ir[:int(.03*SR)]=0
for d,g in ((0.11,7),(0.23,5),(0.41,3.5)): ir[int(d*SR)]+=g
wet=fftconvolve(v,ir); wet/=np.abs(wet).max()
roar=np.r_[v/np.abs(v).max(),np.zeros(ni-1)]*0.85+wet*0.30
r=save('roar',filt(np.tanh(roar*1.15),'lowpass',5200)+filt(roar,'lowpass',160)*0.45)

# ---------------- footfall ----------------
n=int(0.9*SR); t=np.arange(n)/SR
thud=np.sin(2*np.pi*np.cumsum(34+60*np.exp(-t*28))/SR)*np.exp(-t*7.5)
thud+=filt(rng.standard_normal(n),'lowpass',140)*np.exp(-t*11)*5
splash=filt(rng.standard_normal(n),'bandpass',[700,5200])*(np.exp(-t*19)*0.55+np.exp(-((t-0.13)/0.07)**2)*0.10)
step=save('step',np.tanh((thud+splash*0.5)*1.2),0.9)

# ---------------- rain loop ----------------
n=int(6*SR)
rain=filt(rng.standard_normal(n),'bandpass',[500,7000])*0.35+filt(rng.standard_normal(n),'lowpass',420)*0.35
for i in rng.integers(0,n-800,1600):
    f=rng.uniform(1400,5200); k=np.arange(600)/SR; rain[i:i+600]+=np.sin(2*np.pi*f*k)*np.exp(-k*520)*rng.uniform(.3,1.6)
x=int(0.4*SR); rain[:x]=rain[:x]*np.linspace(0,1,x)+rain[-x:]*np.linspace(1,0,x); rain=rain[:-x]
save('rain',rain,0.5)

import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig,ax=plt.subplots(2,1,figsize=(11,6))
ax[0].plot(np.arange(len(r))/SR,r,lw=0.4); ax[0].set_title('roar waveform')
ax[1].specgram(r,NFFT=4096,Fs=SR,noverlap=3584,cmap='magma',vmin=-95,vmax=-30); ax[1].set_ylim(0,5000); ax[1].set_title('roar spectrogram')
plt.tight_layout(); plt.savefig('roar_spec.png',dpi=90)
print('rms roar',np.sqrt((r**2).mean()).round(3),'step',np.sqrt((step**2).mean()).round(3))
