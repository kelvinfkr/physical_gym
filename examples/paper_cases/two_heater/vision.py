"""Evidence extraction for the upright TCLab colour layout in Park et al., Fig. 2a."""
from pathlib import Path
import hashlib, json, sys, io
import numpy as np
from scipy import ndimage
from PIL import Image

def require(ok, why):
    if not ok:
        raise ValueError("REVIEW REQUIRED: " + why)

def inspect_page(path):
    raw=Path(path).read_bytes()
    if raw.startswith(b"%PDF"):
        import fitz
        with fitz.open(stream=raw, filetype='pdf') as doc:
            rawpage=doc[4].get_pixmap(matrix=fitz.Matrix(2,2),alpha=False).tobytes("png")
    else:
        rawpage=raw
    im=Image.open(io.BytesIO(rawpage)).convert("RGB")
    require(abs(im.width/im.height-1224/1584)<.012,"supply the uncropped portrait page 5")
    # Page registration uses the known panel, not the position or spacing of the devices.
    rgb=np.asarray(im.resize((1224,1584)),dtype=float)[235:535,245:614]
    r,g,b=rgb.transpose(2,0,1)
    mask=(g-b>42)&(g>165)&(r>100)
    labels,n=ndimage.label(mask, np.ones((3,3)))
    candidates=[]
    for sy,sx in ndimage.find_objects(labels):
        if 6<=sx.stop-sx.start<=13 and 6<=sy.stop-sy.start<=13:
            candidates.append([(sx.start+sx.stop-1)/2,(sy.start+sy.stop-1)/2])
    pts=np.array(candidates)
    require(len(pts)>=24,"header pins not visible")
    # Locate dense rows. Estimate pitch independently on opposite headers.
    def row(ps):
        require(len(ps)>0,"missing row")
        y=max(ps[:,1],key=lambda y:sum(abs(ps[:,1]-y)<2.8))
        return np.array(sorted(ps[abs(ps[:,1]-y)<2.8].tolist()))
    headers=[row(pts[pts[:,1]<75]),row(pts[pts[:,1]>225])]
    def pitch_of(h):
        dx=np.diff(h[:,0])
        valid=(dx>9)&(dx<16)
        require(sum(valid)>=6,"short header")
        return float(np.mean(dx[valid]))
    pitches=[pitch_of(h) for h in headers]
    pitch=np.mean(pitches)
    require(np.ptp(pitches)/pitch<.04,"opposing headers disagree")
    # A transistor footprint is a row of three pads. Search for pairs of disjoint
    # triplets. A second row of three lead holes per sensor must support each match.
    mid=pts[(pts[:,1]>headers[0][0,1]+5*pitch)&(pts[:,1]<headers[1][0,1]-5*pitch)]
    triples=[]
    for x,y in mid:
        ends=np.array([[x-pitch,y],[x+pitch,y]])
        if all(np.min(np.linalg.norm(mid-end,axis=1))<.15*pitch for end in ends):
            triples.append([x,y])
    require(len(triples)>=2,"heater triplets absent")
    heaters=row(np.array(triples))
    require(len(heaters)==2,"ambiguous or incomplete heater pair")
    # Read the sensor row from the image, allowing attached traces to merge pads.
    def response(x,y):
        xx,yy=round(x),round(y)
        return float(np.mean(mask[yy-4:yy+5,xx-4:xx+5]))
    sensors=[]
    for x,y in heaters:
        votes=[]
        for cy in range(round(y+1.35*pitch),round(y+3.25*pitch)):
            scores=[response(x+i*pitch,cy) for i in [-1,0,1]]
            votes.append((min(scores),np.mean(scores),cy))
        quality,_,sy=max(votes)
        require(quality>.54,"three sensor leads not supported")
        sensors.append([x,float(sy)])
    require(abs(sensors[0][1]-sensors[1][1])<.3*pitch,"inconsistent sensor rows")
    return dict(source_sha256=hashlib.sha256(raw).hexdigest(), normalized_page_px=[1224,1584],
                pitch_px=pitches, header_counts=[len(h) for h in headers],
                heater_centres_px=(heaters+[245,235]).tolist(),
                sensor_centres_px=(np.array(sensors)+[245,235]).tolist())

def graph(features,labels):
    require(isinstance(labels,dict) and not labels.get('review_required'),'uncertain diagram')
    require(all(isinstance(labels.get(key),list) for key in ('top_row_left_to_right','lower_row_left_to_right')),'missing row labels')
    require(labels.get('component_family')=='dual_thermal',"unsupported device class")
    q,t=labels["top_row_left_to_right"],labels["lower_row_left_to_right"]
    require(sorted(q)==['Q1','Q2'] and sorted(t)==['T1','T2'],"confirm all four tags")
    hp,sp=[np.array(features[k]) for k in ('heater_centres_px','sensor_centres_px')]
    require(hp.shape==sp.shape==(2,2),"missing observations")
    require(len(features['pitch_px'])==2 and np.all(np.array(features['pitch_px'])>0),"pitch")
    mm=2.54/np.mean(features['pitch_px'])
    distances=mm*np.linalg.norm(hp[:,None,:]-sp[None,:,:],axis=2)
    pairs={}
    for tag,ds in zip(q,distances):
        j=int(ds.argmin())
        require(0<ds[j]<.6*max(ds),"ambiguous sensor association")
        pairs[tag]=t[j]
    require(len(set(pairs.values()))==2,"two heaters would use one gauge")
    spacing=mm*np.linalg.norm(hp[1]-hp[0])
    require(0<spacing<=25,"outside the two-neighbour template")
    return dict(pairs=pairs,mm_per_pixel=mm,spacing_mm=spacing,
                offset_mm=list(distances.min(axis=1)),candidate_edges=[[],[['Q1','Q2']]],
                assumptions="2.54 mm header pitch; nearest sensor; 25 mm neighbourhood is a proposal rule only")
if __name__=='__main__':
    base=Path(__file__).parent
    f=inspect_page(sys.argv[1])
    print(json.dumps(f,indent=2))
    graph(f,json.loads((base/'hypothesis.json').read_text()))
