#!/usr/bin/env python3
"""Monocular CAM_FRONT reconstruction/VO demo for nuScenes scene-0061.

VO is intentionally monocular: translation scale is ambiguous. For evaluation only,
we fit one global similarity transform to the provided ego poses (Umeyama), then
report aligned ATE. No non-front camera imagery, LiDAR, radar, or annotations are used.
"""
import argparse, json, os, math, glob
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from nuscenes.nuscenes import NuScenes
from pyquaternion import Quaternion


def rot_from_quat(q):
    return Quaternion(q).rotation_matrix

def get_front_records(nusc, scene):
    tok=scene['first_sample_token']; rows=[]
    while tok:
        s=nusc.get('sample',tok); sd=nusc.get('sample_data',s['data']['CAM_FRONT'])
        pose=nusc.get('ego_pose',sd['ego_pose_token'])
        cal=nusc.get('calibrated_sensor',sd['calibrated_sensor_token'])
        rows.append((sd,pose,cal))
        tok=s['next']
    return rows

def umeyama(src, dst):
    """Similarity src->dst: return scale, R, t."""
    a=src.mean(0); b=dst.mean(0); X=src-a; Y=dst-b
    U,S,Vt=np.linalg.svd(X.T@Y/len(src)); D=np.eye(3); D[-1,-1]=np.linalg.det(U@Vt)
    R=U@D@Vt
    var=(X*X).sum()/len(src)
    scale=np.trace(np.diag(S)@D)/max(var,1e-12)
    t=b-scale*(R@a)
    return scale,R,t

def depth_warp(img, depth, shift_px):
    h,w=img.shape[:2]
    # Approximate lateral novel view: disparity proportional to inverse depth.
    d=np.clip(depth,0.05,1.0)
    disp=(shift_px*(1.0-d)).astype(np.float32)
    xx,yy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
    mapx=xx-disp
    out=cv2.remap(img,mapx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--dataroot',default='data/nuscenes')
    ap.add_argument('--out',default='outputs')
    ap.add_argument('--scene',default='scene-0061')
    ap.add_argument('--fps',type=int,default=8)
    ap.add_argument('--max-frames',type=int,default=0)
    ap.add_argument('--depth-model',choices=['midas','none'],default='midas')
    args=ap.parse_args(); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    nusc=NuScenes(version='v1.0-mini',dataroot=args.dataroot,verbose=True)
    scenes=[s for s in nusc.scene if s['name']==args.scene]
    if not scenes: raise RuntimeError(f'{args.scene} not found in v1.0-mini')
    rows=get_front_records(nusc,scenes[0])
    if args.max_frames: rows=rows[:args.max_frames]
    imgs=[]; K=None; gt=[]
    for sd,pose,cal in rows:
        imgs.append(cv2.imread(os.path.join(args.dataroot,sd['filename'])))
        # Ground-truth CAM_FRONT optical-center position in global coordinates.
        ego_R=rot_from_quat(pose['rotation'])
        cam_center=np.asarray(pose['translation'],dtype=float)+ego_R@np.asarray(cal['translation'],dtype=float)
        gt.append(cam_center)
        if K is None: K=np.array(cal['camera_intrinsic'],dtype=np.float64)
    if any(x is None for x in imgs): raise RuntimeError('Missing CAM_FRONT image(s)')
    gt=np.asarray(gt,dtype=float)
    # ORB feature matching + essential matrix; recoverPose gives translation direction only.
    orb=cv2.ORB_create(nfeatures=5000,scaleFactor=1.2,nlevels=8)
    poses=[np.eye(4)]; prev=imgs[0]; kp0,des0=orb.detectAndCompute(cv2.cvtColor(prev,cv2.COLOR_BGR2GRAY),None)
    bf=cv2.BFMatcher(cv2.NORM_HAMMING)
    cloud=[]; cloud_cols=[]
    for i in range(1,len(imgs)):
        cur=imgs[i]; kp1,des1=orb.detectAndCompute(cv2.cvtColor(cur,cv2.COLOR_BGR2GRAY),None)
        T=poses[-1].copy()
        if des0 is not None and des1 is not None and len(des0)>8 and len(des1)>8:
            pairs=bf.knnMatch(des0,des1,k=2)
            good=[m for m,n in pairs if m.distance<0.72*n.distance]
            if len(good)>=8:
                p0=np.float32([kp0[m.queryIdx].pt for m in good]); p1=np.float32([kp1[m.trainIdx].pt for m in good])
                E,mask=cv2.findEssentialMat(p0,p1,K,method=cv2.RANSAC,prob=0.999,threshold=1.2)
                if E is not None:
                    _,R,t,mask2=cv2.recoverPose(E,p0,p1,K,mask=mask)
                    # Compose relative camera motion; arbitrary unit translation.
                    Tnew=np.eye(4); Tnew[:3,:3]=R.T; Tnew[:3,3]=-(R.T@t[:,0])
                    T=T@Tnew
                    # Sparse triangulation in current local pair coordinates.
                    inl=mask2.ravel()>0
                    if inl.sum()>20:
                        P0=K@np.hstack([np.eye(3),np.zeros((3,1))]); P1=K@np.hstack([R,t])
                        X=cv2.triangulatePoints(P0,P1,p0[inl].T,p1[inl].T); X=(X[:3]/X[3]).T
                        valid=(X[:,2]>1)&(X[:,2]<80)&np.isfinite(X).all(1)
                        if valid.any():
                            pts=X[valid]
                            # Map current pair's previous-camera coordinates into accumulated world frame.
                            world=(poses[-1][:3,:3]@pts.T).T+poses[-1][:3,3]
                            cloud.extend(world[::max(1,len(world)//500)].tolist())
                            colors=cur[np.clip(p1[inl][valid][::max(1,len(world)//500),1].astype(int),0,cur.shape[0]-1),np.clip(p1[inl][valid][::max(1,len(world)//500),0].astype(int),0,cur.shape[1]-1)]
                            cloud_cols.extend((colors[:,::-1]/255.0).tolist())
        poses.append(T); prev=cur; kp0,des0=kp1,des1
    est=np.asarray([p[:3,3] for p in poses])
    # Align monocular trajectory to GT using one global Sim(3), solely for metric evaluation.
    scale,R,t=umeyama(est,gt); aligned=(scale*(R@est.T)).T+t
    err=np.linalg.norm(aligned-gt,axis=1); ate=float(np.sqrt(np.mean(err**2)))
    if cloud:
        cloud=(scale*(R@np.asarray(cloud).T)).T+t
    report={'scene':args.scene,'frames':len(imgs),'method':'ORB + essential matrix monocular visual odometry; global Sim(3) alignment to GT for evaluation','ate_rmse_m':ate,'ate_mean_m':float(err.mean()),'ate_median_m':float(np.median(err)),'scale_from_alignment':float(scale),'warning':'Scale is not observable from monocular video alone; reported metric error is after global GT similarity alignment.'}
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    np.savez_compressed(out/'trajectory.npz',estimated=aligned,ground_truth=gt,per_frame_error=err,point_cloud=np.asarray(cloud),point_colors=np.asarray(cloud_cols))
    # Prepare a light-weight monocular depth model. MiDaS is an optional dependency/download.
    depth_net=transform=None
    if args.depth_model=='midas':
        try:
            import torch
            depth_net=torch.hub.load('intel-isl/MiDaS','MiDaS_small')
            depth_net.eval(); transforms=torch.hub.load('intel-isl/MiDaS','transforms'); transform=transforms.small_transform
        except Exception as e:
            print('MiDaS unavailable; using a conservative image-gradient proxy:',e); depth_net=None
    def infer_depth(im):
        if depth_net is not None:
            import torch
            rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB); inp=transform(rgb)
            with torch.no_grad(): pred=depth_net(inp)
            d=pred.squeeze().cpu().numpy(); d=cv2.resize(d,(im.shape[1],im.shape[0]))
            d=(d-d.min())/(d.max()-d.min()+1e-8); return d
        # Fallback is explicitly a visual proxy, not metric depth.
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32)/255
        return cv2.GaussianBlur(gray,(0,0),9)
    # Render three synchronized panels to one MP4.
    h,w=imgs[0].shape[:2]; fig=plt.figure(figsize=(18,6),dpi=100)
    ax1=fig.add_subplot(1,3,1); ax2=fig.add_subplot(1,3,2,projection='3d'); ax3=fig.add_subplot(1,3,3)
    writer=FFMpegWriter(fps=args.fps,metadata={'title':'nuScenes scene-0061 front-only reconstruction'})
    video=out/'scene-0061_front_vo.mp4'
    pc=np.asarray(cloud) if cloud else np.zeros((0,3));
    with writer.saving(fig,str(video),dpi=100):
        for i,im in enumerate(imgs):
            ax1.clear(); ax1.imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)); ax1.set_title('Original CAM_FRONT'); ax1.axis('off')
            ax2.clear()
            if len(pc):
                c=np.asarray(cloud_cols) if len(cloud_cols)==len(pc) else None
                ax2.scatter(pc[:,0],pc[:,1],pc[:,2],s=0.5,c=c,alpha=.35)
            ax2.plot(aligned[:i+1,0],aligned[:i+1,1],aligned[:i+1,2],label='Estimated (GT-aligned)',linewidth=2)
            ax2.plot(gt[:i+1,0],gt[:i+1,1],gt[:i+1,2],label='Ground truth',linewidth=2)
            ax2.scatter(*gt[i],s=20,marker='o'); ax2.set_title(f'3D sparse reconstruction + paths | frame {i+1}/{len(imgs)}')
            ax2.set_xlabel('X (m)'); ax2.set_ylabel('Y (m)'); ax2.set_zlabel('Z (m)'); ax2.legend(loc='upper left',fontsize=7)
            ax3.clear(); shifted=depth_warp(im,infer_depth(im),shift_px=int(w*0.035)); ax3.imshow(cv2.cvtColor(shifted,cv2.COLOR_BGR2RGB)); ax3.set_title('Approx. one-lane-left novel view (monocular depth warp)'); ax3.axis('off')
            fig.tight_layout(); writer.grab_frame()
    plt.close(fig)
    print(json.dumps(report,indent=2)); print('VIDEO',video)

if __name__=='__main__': main()
