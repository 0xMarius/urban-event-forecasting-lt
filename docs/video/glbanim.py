"""Read BoneDry's animated .glb, sample poses, and write static per-frame .glb files."""
import json, struct, copy
import numpy as np
CT={5126:('<f4',4),5123:('<u2',2),5125:('<u4',4),5121:('u1',1)}
N={'SCALAR':1,'VEC3':3,'VEC4':4,'MAT4':16}
def read(p):
    b=open(p,'rb').read(); n=struct.unpack_from('<I',b,12)[0]
    return json.loads(b[20:20+n]), b[20+n+8:]
def write(p,g,bin_):
    j=json.dumps(g,separators=(',',':')).encode(); j+=b' '*(-len(j)%4); bin_+=b'\0'*(-len(bin_)%4)
    open(p,'wb').write(struct.pack('<III',0x46546C67,2,28+len(j)+len(bin_))+struct.pack('<II',len(j),0x4E4F534A)+j+struct.pack('<II',len(bin_),0x004E4942)+bin_)
def acc(g,b,i):
    a=g['accessors'][i]; v=g['bufferViews'][a['bufferView']]; d,s=CT[a['componentType']]; k=N[a['type']]
    assert not v.get('byteStride') or v['byteStride']==s*k
    return np.frombuffer(b,d,a['count']*k,v.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,k)
def channels(g,b):
    an=g['animations'][0]; out=[]
    for c in an['channels']:
        s=an['samplers'][c['sampler']]
        out.append((c['target']['node'],c['target']['path'],acc(g,b,s['input'])[:,0],acc(g,b,s['output'])))
    return out
def pose(g,ch,f):
    h=copy.deepcopy(g); h.pop('animations',None)
    for n,path,t,v in ch: h['nodes'][n].pop('matrix',None); h['nodes'][n][path]=[float(x) for x in v[min(f,len(v)-1)]]
    return h
def world(g):
    W={}
    def loc(n):
        if 'matrix' in n: return np.array(n['matrix']).reshape(4,4).T
        x,y,z,w=n.get('rotation',[0,0,0,1]); M=np.eye(4)
        M[:3,:3]=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])@np.diag(n.get('scale',[1,1,1]))
        M[:3,3]=n.get('translation',[0,0,0]); return M
    def go(i,P):
        W[i]=P@loc(g['nodes'][i])
        for c in g['nodes'][i].get('children',[]): go(c,W[i])
    for r in g['scenes'][g.get('scene',0)]['nodes']: go(r,np.eye(4))
    return W
