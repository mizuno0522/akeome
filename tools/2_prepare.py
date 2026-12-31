# 2. undistort the photos and write the camera file.  usage: 2_prepare.py WORK [max_width]
import sys,pathlib,shutil,numpy as np,pycolmap as pc
W=pathlib.Path(sys.argv[1]);mx=int(sys.argv[2]) if len(sys.argv)>2 else 1920;out=W/'ds';shutil.rmtree(out,ignore_errors=True)
o=pc.UndistortCameraOptions();o.max_image_size=mx;pc.undistort_images(out,W/'work/sparse/0',W/'work/images',undistort_options=o)
r=pc.Reconstruction(out/'sparse');I=sorted(r.images.values(),key=lambda i:i.name);c=list(r.cameras.values())[0];T=[i.cam_from_world() for i in I];P=list(r.points3D.values())
np.savez(out/'cams.npz',names=[i.name for i in I],R=[t.rotation.matrix() for t in T],t=[t.translation for t in T],K=c.params,wh=[c.width,c.height],X=[p.xyz for p in P],C=[p.color for p in P]);print(r.summary())
