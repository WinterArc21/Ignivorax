"""Lays roar, footfalls and rain over video_silent.mp4 -> media/walk_roar.mp4"""
import numpy as np, subprocess, json, wave, os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SR=44100; DUR=12.0
def load(n): return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f'web/{n}.mp3','-f','f32le','-ac','1','-ar',str(SR),'-'],capture_output=True,check=True).stdout,np.float32)
ev=json.load(open('events.json')); t0=ev['start']+1/30
out=np.zeros(int(DUR*SR),np.float32); rng=np.random.default_rng(2)
def put(x,at,vol):
    i=int(max(0,at)*SR); x=x[:len(out)-i]; out[i:i+len(x)]+=x*vol
rain=load('rain'); out+=np.resize(rain,len(out))*0.22
step=load('step'); n=0
for s in ev['steps']:
    if 0<=s-t0<DUR:
        r=rng.uniform(.92,1.08); put(np.interp(np.arange(0,len(step)-1,r),np.arange(len(step)),step).astype(np.float32),s-t0,0.55); n+=1
put(load('roar'),ev['roar']-t0,1.0)
f=int(0.4*SR); out[:f]*=np.linspace(0,1,f); out[-int(.6*SR):]*=np.linspace(1,0,int(.6*SR))
out*=0.93/np.abs(out).max()
with wave.open('mix.wav','wb') as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((out*32767).astype(np.int16).tobytes())
subprocess.run(['ffmpeg','-y','-v','error','-i','video_silent.mp4','-i','mix.wav','-c:v','copy','-c:a','aac','-b:a','192k','-shortest','-movflags','+faststart','out_tmp.mp4'],check=True)
os.makedirs('media',exist_ok=True); os.replace('out_tmp.mp4','media/walk_roar.mp4'); os.remove('mix.wav')
print('footfalls in video',n,'roar at',round(ev['roar']-t0,2))
