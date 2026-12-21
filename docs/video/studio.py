"""Place kit parts, render frames with Jolteon, and share the camera with Manim. World: Z-up, metres."""
import json, hashlib, shutil, subprocess, time, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from glbanim import read, write
R=Path(__file__).resolve().parent
J=Path(os.environ.get('JOLT_WIN') or 'C:/Users/Marius/dev/math-video/tools/jolteon/target/release/jolteon.exe')  # absolute Windows path for subprocess
W,H=1920,1080
C=np.array([[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1.]])  # Z-up -> glTF Y-up
Ci=C.T
def T(x=0,y=0,z=0): M=np.eye(4); M[:3,3]=(x,y,z); return M
def Sc(x,y=None,z=None): return np.diag([x,x if y is None else y,x if z is None else z,1.])
def Rx(a): c,s=np.cos(a),np.sin(a); return np.array([[1,0,0,0],[0,c,-s,0],[0,s,c,0],[0,0,0,1.]])
def Ry(a): c,s=np.cos(a),np.sin(a); return np.array([[c,0,s,0],[0,1,0,0],[-s,0,c,0],[0,0,0,1.]])
def Rz(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1.]])
def up(a): return Ry(-a)   # positive angle lifts +X towards +Z
def srgb(h): v=np.array([int(h[i:i+2],16) for i in(1,3,5)])/255; return np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4).tolist()
class Cam:
    def __init__(s,pos,tgt,fov):
        s.pos,s.tgt,s.fov=np.array(pos,float),np.array(tgt,float),float(fov)
        s.f=(s.tgt-s.pos)/np.linalg.norm(s.tgt-s.pos); s.r=np.cross(s.f,[0,0,1]); s.r/=np.linalg.norm(s.r); s.u=np.cross(s.r,s.f)
    def S(s,p):
        """World point -> Manim screen point."""
        d=np.asarray(p,float)-s.pos; k=H/2/np.tan(np.radians(s.fov/2)); z=d@s.f
        return np.array([k*(d@s.r)/z/135,k*(d@s.u)/z/135,0])
    def jolt(s): v=lambda a:','.join(f'{x:.5f}' for x in a); return f'camera(fov={s.fov}, pos=({v(s.pos)}), target=({v(s.tgt)}))'
KIT=None
def kit():
    global KIT
    if KIT is None:
        g,b=read(R/'tpkit.glb'); KIT=(g,b,{n['name']:n for n in g['nodes'] if 'mesh' in n})
    return KIT
def build(items,path):
    """items: (part, 4x4 matrix[, colour hex[, glow]])"""
    g,b,nodes=kit(); h={k:g[k] for k in('asset','accessors','bufferViews','buffers')}
    h['materials']=[json.loads(json.dumps(m)) for m in g['materials']]; h['meshes']=[]; h['nodes']=[]; seen={}
    for it in items:
        part,M=it[0],it[1]; col=it[2] if len(it)>2 else None; glow=it[3] if len(it)>3 else 0
        key=(part,col,glow)
        if key not in seen:
            m=json.loads(json.dumps(g['meshes'][nodes[part]['mesh']]))
            if col:
                h['materials'].append({'name':f'c{len(h["materials"])}','pbrMetallicRoughness':{'baseColorFactor':[0,0,0,1] if glow else srgb(col)+[1],'metallicFactor':0,'roughnessFactor':1.0 if glow else .5},**({'emissiveFactor':srgb(col)} if glow else {})})
                for p in m['primitives']: p['material']=len(h['materials'])-1
            m['name']=f'm{len(h["meshes"])}'; h['meshes'].append(m); seen[key]=len(h['meshes'])-1
        G=C@M@Ci
        h['nodes'].append({'name':f'{part}_{len(h["nodes"])}','mesh':seen[key],'matrix':[float(x) for x in G.T.reshape(-1)]})
    h['scenes']=[{'nodes':list(range(len(h['nodes'])))}]; h['scene']=0; write(path,h,b)
LIGHT='env("studio_3point", ev=-1.3, rot=25) + area_light("key", size=(2,2), power={p}, temp=5600, pos=({x},{y},{z})) | aim(scene)'
def frame_png(items,cam,out,mode='fast',spp=32,key=(-3.5,-3.5,4.5,900),flat=False):
    tmp=R/'work'/f'{Path(out).parent.name}_{Path(out).stem}'; build(items,tmp.with_suffix('.glb'))
    light='env("studio_3point", ev=-12)' if flat else LIGHT.format(x=key[0],y=key[1],z=key[2],p=key[3])
    tmp.with_suffix('.jolt').write_text(f'scene = import("{tmp.name}.glb")\nrig = {light}\ncam = {cam.jolt()}\nrender(engine="{mode}", res=({W},{H}), spp={spp}, shadow_samples=8, tone="standard", denoise="atrous", bloom=0, transparent=true, strict=false)\n'.replace(' shadow_samples=8,',''))
    r=subprocess.run([str(J),'eval',str(tmp.with_suffix('.jolt')),'--backend','cpu','--no-strict','--out',str(out)],capture_output=True,text=True)
    tmp.with_suffix('.glb').unlink(); tmp.with_suffix('.jolt').unlink()
    if r.returncode or 'nan=0' not in r.stdout: raise RuntimeError(f'{out}: {r.stdout[:600]}{r.stderr[:600]}')
    return r.stdout
def render_shot(name,N,items,cam,workers=3,step=1,**kw):
    """items(i), cam(i) -> frame i. Identical frames are rendered once. Re-runs skip unchanged frames."""
    d=R/'shots'/name; d.mkdir(parents=True,exist_ok=True); man=d/'hash.json'; old=json.loads(man.read_text()) if man.exists() else {}
    new={}; first={}; todo=[]; copies=[]; t=time.time()
    for i in range(0,N,step):
        it,c=items(i),cam(i) if callable(cam) else cam
        s=hashlib.sha1((str([(x[0],np.round(x[1],5).tolist(),x[2:]) for x in it])+c.jolt()+str(sorted(kw.items()))).encode()).hexdigest()
        new[str(i)]=s; out=d/f'{i:04d}.png'
        if old.get(str(i))==s and out.exists(): first.setdefault(s,i); continue
        if s in first: copies.append((first[s],i)); continue
        first[s]=i; todo.append((it,c,out))
    with ThreadPoolExecutor(workers) as ex: list(ex.map(lambda a:frame_png(*a,**kw),todo))
    for a,b_ in copies: shutil.copyfile(d/f'{a:04d}.png',d/f'{b_:04d}.png')
    man.write_text(json.dumps({**old,**new})); print(f'{name}: {N} frames, rendered {len(todo)}, copied {len(copies)}, {time.time()-t:.0f} s',flush=True)
def over_black(p,out=None):
    from PIL import Image
    im=Image.open(p).convert('RGBA'); c=Image.new('RGBA',im.size,(0,0,0,255)); c.alpha_composite(im); return c.convert('RGB')
