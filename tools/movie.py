"""Films the live page on its own clock -> video_silent.mp4 + events.json.

    python tools/movie.py preview | full        then: python tools/mix.py
"""
import asyncio, sys, base64, subprocess, json, os, numpy as np, wave, film
from playwright.async_api import async_playwright
FPS,DUR,W,H=30,12.0,1280,720
ROAR_AT=3.8
SETUP="""(()=>{const a=window.__api;
 document.querySelector('nav').style.display='none';document.querySelector('header p').style.display='none';
 a.setRate(1);a.view('film');
 // camera keys: [time, position, target]
 const K=[[0,[1.5,2.0,16.0],[.3,2.7,0]],[3.8,[9.6,1.9,11.2],[.7,2.9,0]],[5.0,[11.0,3.3,6.9],[4.1,3.85,0]],
          [7.4,[11.5,3.0,6.3],[4.4,3.9,0]],[9.3,[13.2,1.5,7.6],[1.0,2.8,0]],[12,[11.6,1.45,10.6],[.6,2.7,0]]];
 const ease=x=>x*x*(3-2*x);
 window.film={t:2.0,k:0,roared:false,start:2.0,
  frame(){const s=this.k/30;
   if(!this.roared&&s>=%f){a.roar();this.roared=true;}
   let i=0;while(i<K.length-2&&s>K[i+1][0])i++;
   const [t0,p0,q0]=K[i],[t1,p1,q1]=K[i+1],u=ease(Math.min(1,Math.max(0,(s-t0)/(t1-t0))));
   a.camera.position.set(...p0.map((v,j)=>v+(p1[j]-v)*u));a.controls.target.set(...q0.map((v,j)=>v+(q1[j]-v)*u));
   this.t+=1/30;a.step(this.t,1/30);this.k++;}};
 // let the walk settle before the first frame
 for(let i=0;i<60;i++){a.setRate(.2);a.step(i/30,1/30)} a.setRate(1);
})()"""%ROAR_AT
async def main(mode):
    async with async_playwright() as p:
        b,pg=await film.open_page(p,W,H)
        await pg.evaluate(SETUP)
        if mode=='preview':
            done=0
            for s in (0.1,4.3,5.6,9.6):
                k=int(s*FPS)
                await pg.evaluate(f"(()=>{{const a=window.__api;a.setRate(.2);while(window.film.k<{k})window.film.frame();a.setRate(1);window.film.frame();}})()")
                await pg.screenshot(path=f'{film.ROOT}/mv_{int(s*10)}.png',timeout=200000)
        else:
            tmp=f'{film.ROOT}/video_tmp.mp4'
            ff=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','image2pipe','-framerate',str(FPS),'-c:v','mjpeg','-i','-',
                 '-vf',f'scale={W}:{H},fade=t=in:d=0.4,fade=t=out:st={DUR-0.6}:d=0.6,format=yuv420p','-c:v','libx264','-crf','19','-preset','veryfast',tmp],stdin=subprocess.PIPE)
            await pg.evaluate("""window.grab=()=>{window.film.frame();
               const g=window.grab.c||(window.grab.c=document.createElement('canvas'));g.width=1280;g.height=720;const x=g.getContext('2d');
               x.drawImage(document.querySelector('canvas'),0,0,1280,720);
               x.shadowColor='#000';x.shadowBlur=12;x.fillStyle='#e9e4da';x.font='800 40px Georgia,serif';x.letterSpacing='6px';x.fillText('IGNIVORAX',28,58);x.shadowBlur=0;
               return g.toDataURL('image/jpeg',.92).split(',')[1];}""")
            total=int(DUR*FPS)
            for i in range(0,total,15):
                frames=await pg.evaluate(f"Array.from({{length:{min(15,total-i)}}},()=>window.grab())")
                for f in frames: ff.stdin.write(base64.b64decode(f))
                if i%60==0: print('frame',i,flush=True)
            ff.stdin.close(); assert ff.wait()==0
            ev=await pg.evaluate("({start:window.film.start,steps:window.__api.S.steps,roar:window.__api.S.roarSoundAt})")
            json.dump(ev,open(f'{film.ROOT}/events.json','w')); os.rename(tmp,f'{film.ROOT}/video_silent.mp4')
            print('video ok',ev['roar']-ev['start'],len(ev['steps']))
        await b.close()
asyncio.run(main(sys.argv[1]))
