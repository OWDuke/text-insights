import sys, numpy as np, cv2
from PIL import Image
od, ref_side, ref_front, out = sys.argv[1:5]
def comp(raw, ref, fn, crop=None):
    r = np.array(Image.open(raw).convert('RGBA')).astype(float)/255
    b = np.array(Image.open(ref).convert('RGB')).astype(float)/255
    if crop: b = b[:crop]
    a = r[...,3:4]*0.55
    tint = np.array([1.0,0.35,0.1])
    col = r[...,:3]*0.5 + tint*0.5
    o = b*(1-a) + col*a
    # draw model silhouette edge
    m = (r[...,3]>0.5).astype(np.uint8)
    e = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3,3),np.uint8)).astype(bool)
    o[e] = (0,0.6,1)
    Image.fromarray((o*255).astype(np.uint8)).save(fn)
comp(od+'/side_raw.png', ref_side, out+'_side.png', 560)
comp(od+'/front_raw.png', ref_front, out+'_front.png')
