"""
beat-gate: band-separated beat tracking with a rotation-invariant snare contrast.
Only change from 006 (pre-fixed): snare_contrast = max over 4 rotations r=0..3 of
  contrast_r, where snare set for rotation r is k%4 in {(1+r)%4, (3+r)%4},
  other set is the complement, contrast_r = (mean high on snare set - mean high on other set)
  / (mean high on all grid beats + eps), final contrast clipped below at 0.
All other definitions, thresholds (H1 <=2 BPM, H2 <=60ms, H3 pad conf < musical min),
generator, bands, scoring, confidence, interpolation are identical to beat_gate006.py.
Note: rotations r and r+2 give the same partition (snare every 2 beats), so the
4-rotation max reduces to |contrast_0|; this is recorded, not hidden.
"""
import numpy as np, json
from scipy.signal import stft
SR=22050

def musical(bpm, dur=12.0, drums=True, seed=0):
    rng=np.random.default_rng(seed)
    x=rng.normal(0,0.003,int(SR*dur))
    beats=[]; t=0.5; beat_idx=0
    roots=[110.0,87.31,130.81,98.0]
    while t < dur-0.3:
        n=int(t*SR); bar=(beat_idx//4)%4; root=roots[bar]
        if drums:
            tt=np.arange(int(SR*0.15))/SR; kick=0.9*np.exp(-tt*25)*np.sin(2*np.pi*60*tt)
            x[n:n+len(kick)]+=kick
            if beat_idx%4 in (1,3):
                m=int(SR*0.12); sn=rng.normal(0,0.5,m)*np.exp(-np.arange(m)/(SR*0.04))
                x[n:n+m]+=sn
            nh=int((t+30.0/bpm)*SR); m=int(SR*0.03); hh=rng.normal(0,0.25,m)*np.exp(-np.arange(m)/(SR*0.01))
            if nh+m < len(x): x[nh:nh+m]+=hh
        for k in range(2):
            nb=int((t+k*30.0/bpm)*SR); m=int(SR*0.22); tt=np.arange(m)/SR
            note=0.35*np.exp(-tt*6)*np.sin(2*np.pi*root*tt)*(1-np.exp(-tt*200))
            if nb+m < len(x): x[nb:nb+m]+=note
        if beat_idx%4==0:
            m=int(SR*1.5); tt=np.arange(m)/SR
            chord=sum(0.12*np.sin(2*np.pi*root*f*tt) for f in (2,2.5,3))
            env=(1-np.exp(-tt*8))*np.exp(-tt*1.2)
            if n+m < len(x): x[n:n+m]+=chord*env
        beats.append(t); t+=60.0/bpm; beat_idx+=1
    return x.astype(np.float32), np.array(beats)

def pad_only():
    rng=np.random.default_rng(7); xp=rng.normal(0,0.003,SR*12).astype(np.float64)
    for bar_t in np.arange(0.5,11,2.0):
        n=int(bar_t*SR); m=int(SR*1.5); tt=np.arange(m)/SR
        chord=sum(0.12*np.sin(2*np.pi*110*f*tt) for f in (2,2.5,3)); env=(1-np.exp(-tt*8))*np.exp(-tt*1.2)
        xp[n:n+m]+=chord*env
    return xp.astype(np.float32)

def rotation_contrasts(high_c, idx):
    ks=np.arange(len(idx)); denom=high_c[idx].mean()+1e-9; vals=[]
    for r in range(4):
        snare_set={(1+r)%4,(3+r)%4}
        sn_mask=np.array([(k%4) in snare_set for k in ks]); ki_mask=~sn_mask
        vals.append(float((high_c[idx[sn_mask]].mean()-high_c[idx[ki_mask]].mean())/denom))
    return vals

def estimate_band(x):
    hop=256
    f,tt,Z=stft(x, fs=SR, nperseg=2048, noverlap=2048-hop, boundary=None, padded=False)
    mag=np.abs(Z)
    def flux(mask):
        m=mag[mask,:]
        return np.sum(np.maximum(0,np.diff(m,axis=1)),axis=0)
    low=flux(f<80); high=flux(f>=4000); times=tt[1:]
    hop_s=hop/SR; fps=1/hop_s
    ac=np.correlate(low,low,mode='full')[len(low)-1:]; ac/=(ac[0]+1e-9)
    lag_min=int(fps*60/200); lag_max=int(fps*60/40)
    lags=np.arange(lag_min,lag_max)
    low_c=low-low.mean(); high_c=high
    best_score=-1; best=None; scores={}
    for L in lags:
        bp=None
        for phase in range(int(L)):
            idx=np.arange(phase,len(low_c),int(L)); s=low_c[idx].sum()
            if bp is None or s>bp[0]: bp=(s,phase,idx)
        _,phase,idx=bp
        if len(idx)>=8:
            vals=rotation_contrasts(high_c, idx)
            contrast=max(0.0, max(vals)); best_rot=int(np.argmax(vals))
        else:
            contrast=0.0; best_rot=-1; vals=[0.0]*4
        score=float(ac[L])*(1.0+contrast)
        scores[int(L)]=(score,float(ac[L]),contrast,best_rot)
        if score>best_score:
            best_score=score; best=(int(L),phase,idx,contrast,best_rot)
    L,phase,idx,contrast,best_rot=best
    lag_list=sorted(scores); sarr=np.array([scores[l][0] for l in lag_list]); pk=lag_list.index(L)
    shift=0.0
    if 0<pk<len(sarr)-1:
        a,b,c_=sarr[pk-1],sarr[pk],sarr[pk+1]; denom=(a-2*b+c_)
        shift=0.5*(a-c_)/denom if denom!=0 else 0.0
    period_f=L+shift; bpm=float(60/(period_f*hop_s))
    conf=float(ac[L]/(np.median(ac[lag_min:lag_max])+1e-9))
    bt=times[idx]
    # diagnostic for lags 40/41 at 128-equivalent scale: record scores if present
    diag_scores={str(l):{'score':round(scores[l][0],4),'low_ac':round(scores[l][1],4),'contrast_rotmax':round(scores[l][2],4),'best_rot':scores[l][3]} for l in (40,41) if l in scores}
    return bpm, conf, bt, {'chosen_lag':L,'snare_contrast_rotmax':round(contrast,4),'best_rotation':best_rot,'low_ac':round(float(ac[L]),4),'lag40_41':diag_scores}

def mae(est,true): return float(np.mean([np.min(np.abs(est-t)) for t in true]))*1000

R={}
for bpm in (100,128):
    x,true=musical(bpm,seed=bpm); b,c,bt,diag=estimate_band(x)
    R[f'music_{bpm}']={'true_bpm':bpm,'est_bpm':round(b,2),'err_bpm':round(abs(b-bpm),2),'conf':round(c,2),'beat_mae_ms':round(mae(bt,true),1),**diag}
b,c,bt,diag=estimate_band(pad_only()); R['pad_only']={'est_bpm':round(b,2),'conf':round(c,2),**diag}
st=[R['music_100'],R['music_128']]
out={'results':R,'H1_tempo':all(s['err_bpm']<=2 for s in st),'H2_beat_ms':all(s['beat_mae_ms']<=60 for s in st),
 'H3_pad_conf_below_musical_min': R['pad_only']['conf'] < min(s['conf'] for s in st)}
print(json.dumps(out,indent=2,ensure_ascii=False))
