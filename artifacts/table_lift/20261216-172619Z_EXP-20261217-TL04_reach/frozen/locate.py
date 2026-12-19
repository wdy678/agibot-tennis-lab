"""TL02 single RGB observation and wrist targeting. No trial coordinates here."""
import numpy as np
from scipy.ndimage import label, find_objects

CAMERA = dict(lookat=[.66,.24,.78],distance=.29,azimuth=90.,elevation=-42.,
              shape=[480,640],fovy=45.,sphere_radius=.020,center_z=.78)


def capture(renderer,d):
    import mujoco as mj
    cam=mj.MjvCamera()
    cam.lookat[:]=CAMERA["lookat"]
    cam.distance=CAMERA["distance"]
    cam.azimuth=CAMERA["azimuth"]
    cam.elevation=CAMERA["elevation"]
    opt=mj.MjvOption()
    opt.geomgroup[3:]=0
    renderer.update_scene(d,camera=cam,scene_option=opt)
    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
    return renderer.render()


def locate(rgb):
    """Recover world XY from the orange sphere silhouette on a calibrated plane."""
    h,w=CAMERA["shape"]
    if rgb.shape!=(h,w,3):
        raise ValueError("unrecognized camera")
    r,g,b=rgb.astype(float).transpose(2,0,1)
    mask=(r>28)&(r>1.4*g)&(g>1.6*b)&(g>10)
    labels,_=label(mask)
    candidates=[]
    for i,box in enumerate(find_objects(labels),1):
        yy,xx=box
        width,height=xx.stop-xx.start,yy.stop-yy.start
        if not (62<=width<=100 and 62<=height<=100 and .92<=width/height<=1.08):
            continue
        v,u=np.where(labels[box]==i)
        density=len(u)/(width*height)
        if not .73<=density<=.84:
            continue
        u0,v0=u.mean()+xx.start+.5,v.mean()+yy.start+.5
        candidates.append((u0,v0,len(u)))
    if len(candidates)!=1:
        raise ValueError(f"found {len(candidates)} candidate spheres")
    u,v,pixels=candidates[0]
    az,el=np.deg2rad([CAMERA["azimuth"],CAMERA["elevation"]])
    forward=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
    right=np.array([np.sin(az),-np.cos(az),0])
    up=np.cross(right,forward)
    origin=np.asarray(CAMERA["lookat"])-forward*CAMERA["distance"]
    focal=h/(2*np.tan(np.deg2rad(CAMERA["fovy"])/2))
    offset=((u-w/2)*right+(h/2-v)*up)/focal
    depth=CAMERA["distance"]
    # The center of a perspective sphere silhouette differs slightly from the
    # perspective projection of its center. Invert the conic center shift.
    for _ in range(5):
        ray=forward+offset*(1-(CAMERA["sphere_radius"]/depth)**2)
        depth=(CAMERA["center_z"]-origin[2])/ray[2]
    point=origin+depth*ray
    return dict(uv=[u,v],pixels=pixels,xy_m=point[:2].tolist())



def camera_view(model):
    import mujoco as mj
    assert abs(model.vis.global_.fovy-CAMERA["fovy"])<1e-9
    model.vis.map.znear=.001
    return mj.Renderer(model,*CAMERA["shape"])
