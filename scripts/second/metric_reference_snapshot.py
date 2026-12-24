from common import *
from collections import defaultdict
from analyze_replication_errors import threshold_counts
from pcdet.datasets.kitti.kitti_object_eval_python import eval as keval

def get_contexts(predictions, infos, overlaps):
    result = []
    for dt, info, ov in zip(predictions, infos, overlaps):
        gt = info['annos']; classes = []
        gd = np.c_[gt['bbox'],gt['alpha']].astype(np.float64)
        dd = np.c_[dt['bbox'],dt['alpha'],dt['score']].astype(np.float64)
        for c in range(3):
            valid, ig, idt, dc = keval.clean_data(gt,dt,c,1)
            classes.append((valid,np.asarray(ig,dtype=np.int64),np.asarray(idt,dtype=np.int64),np.asarray(dc,dtype=np.float64).reshape(-1,4)))
        result.append(dict(gd=gd,dd=dd,ov=ov,classes=classes))
    return result

def ap_r40(contexts, c):
    thresholds=[];valid_total=0
    for x in contexts:
        valid,ig,idt,dc=x['classes'][c];valid_total+=valid
        st=keval.compute_statistics_jit(x['ov'],x['gd'],x['dd'],ig,idt,dc,2,IOU[c],0.,False,False)
        thresholds.extend(st[4])
    thresholds=np.asarray(keval.get_thresholds(np.asarray(thresholds),valid_total),dtype=np.float64)
    precision=np.zeros(41,dtype=np.float64)
    if len(thresholds):
        counts=np.zeros((len(thresholds),3),dtype=np.int64)
        for x in contexts:
            _,ig,idt,dc=x['classes'][c]
            counts+=threshold_counts(x['ov'],x['gd'],x['dd'],ig,idt,dc,IOU[c],thresholds)
        precision[:len(thresholds)]=np.divide(counts[:,0],counts[:,0]+counts[:,1],out=np.zeros(len(counts)),where=counts[:,0]+counts[:,1]>0)
    precision=np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(precision[1:])/40*100)

def point(contexts,c,cut):
    counts=np.zeros(3,dtype=np.int64);valid=0
    for x in contexts:
        n,ig,idt,dc=x['classes'][c];valid+=n
        counts+=threshold_counts(x['ov'],x['gd'],x['dd'],ig,idt,dc,IOU[c],np.array([cut]))[0]
    return counts,valid

def exact_curve(contexts,c):
    initial=np.zeros(3,dtype=np.int64);events=defaultdict(lambda:np.zeros(3,dtype=np.int64));valid=0
    for x in contexts:
        n,ig,idt,dc=x['classes'][c];valid+=n
        relevant=np.unique(x['dd'][idt!=-1,-1])
        cuts=np.r_[0.,np.nextafter(relevant,np.inf)]
        cc=threshold_counts(x['ov'],x['gd'],x['dd'],ig,idt,dc,IOU[c],cuts)
        initial+=cc[0]
        for cut,change in zip(cuts[1:],np.diff(cc,axis=0)):
            if np.any(change):events[float(cut)]+=change
    cuts=np.asarray([0.,*sorted(events)],dtype=np.float64)
    changes=np.asarray([events[t] for t in cuts[1:]],dtype=np.int64).reshape(-1,3)
    counts=np.vstack([initial,initial+np.cumsum(changes,axis=0)])
    assert np.all(counts>=0)
    return cuts,counts,valid

def choose(curve,target_tp):
    cuts,counts,valid=curve
    eligible=np.flatnonzero(counts[:,0]>=target_tp)
    if not len(eligible):
        return None
    j=min(eligible,key=lambda j:(counts[j,1],counts[j,0]-target_tp,-cuts[j]))
    return float(cuts[j]),counts[j].copy(),valid
