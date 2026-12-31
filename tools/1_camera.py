# 1. camera positions from photos.  usage: 1_camera.py WORK   (reads WORK/photos/*.jpg, landscape 4:3)
import sys,pathlib,shutil
from PIL import Image
import pycolmap as pc, numpy as np
S=pathlib.Path(sys.argv[1]); W=S/'work'; I=W/'images'; I.mkdir(parents=True,exist_ok=True)
fl=set()
for p in sorted(q for q in (S/'photos').iterdir() if q.suffix.lower() in('.jpg','.jpeg')):
    im=Image.open(p); fl.add(im.getexif().get_ifd(0x8769).get(41989))
    im.convert('RGB').resize((2016,1512),Image.LANCZOS).save(I/(p.stem+'.jpg'),quality=96)  # raw sensor orientation, no EXIF
print('f35',fl)
db=W/'db.db'; db.unlink(missing_ok=True)
ro=pc.ImageReaderOptions(); ro.camera_model='OPENCV'; ro.camera_params='1631,1631,1008,756,0,0,0,0'
eo=pc.FeatureExtractionOptions(); eo.num_threads=4; eo.sift.max_num_features=8000; eo.sift.estimate_affine_shape=True; eo.sift.domain_size_pooling=True
pc.extract_features(db,I,camera_mode=pc.CameraMode.SINGLE,reader_options=ro,extraction_options=eo)
mo=pc.FeatureMatchingOptions(); mo.guided_matching=True
pc.match_exhaustive(db,matching_options=mo)
shutil.rmtree(W/'sparse',ignore_errors=True); (W/'sparse').mkdir()
m=pc.incremental_mapping(db,I,W/'sparse')
for k,r in m.items(): print(k,r.summary()); print([c.params for c in r.cameras.values()])
