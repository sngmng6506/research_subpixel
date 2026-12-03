"""Exploratory shared-failure audit. No model tuning; truth-start is diagnostic only.
For both-fail positions, replay frozen solver and change only initial center parameter
(to truth minus same coarse offset). Compare success and solution/loss agreement.
Opposite/same sign and midpoint are descriptive, not causal bias decomposition.
"""
import argparse, hashlib, inspect, io, json, math, zipfile
from pathlib import Path
import numpy as np
import openpyxl
from PIL import Image
from scipy.ndimage import spline_filter
import direct_polynomial as dp
import sample15_transfer as s15
from selection_headroom import load, hit, T, EXPECTED
R=Path(__file__).parent
sha=lambda b:hashlib.sha256(b).hexdigest()
# Instrument exactly the frozen function: no changed loss, iterations or bounds.
source=inspect.getsource(dp.fit)
assert source.count('p=np.zeros(basis.shape[1]); cond=None')==1
source=source.replace('def fit(ref,coef,x,y,w,model):','def fit_start(ref,coef,x,y,w,model,start=0.):').replace('p=np.zeros(basis.shape[1]); cond=None','p=np.zeros(basis.shape[1]); p[0]=start; cond=None')
exec(compile(source,'<frozen fit with explicit initial center>','exec'),dict(dp.__dict__),globals())
# exec separate globals/locals: function globals hold frozen module globals

def result(ref,coef,x,y,model,start=0.,coarse=None):
    if coarse is None:return fit_start(ref,coef,x,y,29,model,start)
    W=20;a=ref[y-W:y+W+1,x-W:x+W+1];c=coef[y+coarse-W:y+coarse+W+1,x-W:x+W+1];assert a.shape==c.shape==(41,41)
    q=fit_start(a,c,W,W,29,model,start)
    if q is not None:q['u']+=coarse
    return q

def audit_group(name,case,ref,tar,positions,records,summary,rows,coarse_search=False):
    c=spline_filter(tar);S=summary.setdefault(name,{k:0 for k in ['n','both_fail','both_valid','one_invalid','both_invalid','same_sign','opposite_sign','close_agreement','midpoint_success','other_model_success','coarse_error_gt1','replays','truth_start_attempts','truth_start_successes','truth_start_either_success','truth_start_both_valid_same_solution','truth_start_lower_loss','truth_start_original_invalid_now_valid']})
    for (x,y,t),q in zip(positions,records):
        S['n']+=1;a,b=q['affine'],q['even4'];ha=hit(a['u'] if a else None,t);hb=hit(b['u'] if b else None,t)
        if ha or hb:continue
        S['both_fail']+=1
        if a and b:
            S['both_valid']+=1;ea,eb=a['u']-t,b['u']-t
            S['same_sign']+=ea*eb>0;S['opposite_sign']+=ea*eb<0;S['close_agreement']+=abs(ea-eb)<=T;S['midpoint_success']+=abs((ea+eb)/2)<=T
        elif a or b:S['one_invalid']+=1
        else:S['both_invalid']+=1
        S['other_model_success']+=any(hit(v['u'] if v else None,t) for k,v in q.items() if k not in ('affine','even4'))
        coarse=s15.initial(ref,tar,x,y) if coarse_search else None
        if coarse_search:
            assert coarse is not None;S['coarse_error_gt1']+=abs(coarse-t)>1
        out={};success=False
        for model,old in [('affine',a),('even4',b)]:
            replay=result(ref,c,x,y,model,coarse=coarse);assert (replay is None)==(old is None),(name,case,x,y,model,replay,old)
            if old:assert abs(replay['u']-old['u'])<1e-10 and abs(replay['loss']-old['loss'])<1e-12,(name,case,x,y,model,replay,old)
            S['replays']+=1;start=t-(coarse or 0);assert abs(start)<=2
            new=result(ref,c,x,y,model,start,coarse);S['truth_start_attempts']+=1;ok=hit(new['u'] if new else None,t);S['truth_start_successes']+=ok;success|=ok
            if old and new:
                S['truth_start_both_valid_same_solution']+=abs(old['u']-new['u'])<=1e-4 and abs(old['loss']-new['loss'])<=1e-9
                S['truth_start_lower_loss']+=new['loss']<old['loss']-1e-9
            elif new:S['truth_start_original_invalid_now_valid']+=1
            out[model]={'original':old,'truth_start':new}
        S['truth_start_either_success']+=success;rows.append(dict(group=name,case=case,x=x,y=y,truth=t,coarse=coarse,models=out))

def decode(z):return {n:np.asarray(Image.open(io.BytesIO(z.read(n))),float) for n in z.namelist() if n.endswith('.tif')}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();assert not args.out.exists()
    assert sha((R/'direct_polynomial.py').read_bytes())=='48d2956eb09f300db7bee8266acf0aed97dd330dd28c34de22c401e8a509761d'
    assert sha((R/'sample15_transfer.py').read_bytes())=='bf53302e0727d87f5b5418fc8d992b12dbc6c2147701d8a602f8a2b6cf7d2adc'
    summ={};rows=[];d=load('direct_polynomial.json');folder=R.parent/'files';paths={k:folder/('DIC_Challenge_Star_Noise'+suffix+'.tif') for k,suffix in [('ref','_Ref'),('def','_Def')]};assert all(sha(p.read_bytes())==d['hashes'][k] for k,p in paths.items());ims={k:np.asarray(Image.open(p),float) for k,p in paths.items()};q={('affine9' if r['width']==9 else r['model']):r['estimates'] for r in d['rows'] if r['pair']=='def'}
    audit_group('Star5','def',ims['ref'],ims['def'],[(x,d['center_y'],.5) for x in d['xs']],[{k:v[i] for k,v in q.items()} for i in range(len(d['xs']))],summ,rows)
    print('Star5',summ['Star5'],flush=True)
    archive=folder/'2D-Challenge 1.0-20261201T080516Z-1-001.zip'
    with zipfile.ZipFile(archive) as z:blob14=z.read('2D-Challenge 1.0/Sample14.zip');blob15=z.read('2D-Challenge 1.0/Sample15.zip');book=z.read('2D-Challenge 1.0/2D Challenge 1.0 set descriptions.xlsx')
    d=load('sample14_transfer.json');assert sha(blob14)==d['sample_sha256'] and sha(book)==d['workbook_sha256'];ws=openpyxl.load_workbook(io.BytesIO(book),read_only=True,data_only=True)['Sample14_EulerCorrected'];truth={int(a[0]):[float(a[i]) for i in (1,3,5)] for a in list(ws.values)[2:] if a[0] is not None}
    with zipfile.ZipFile(io.BytesIO(blob14)) as z:ims=decode(z)
    for j,k in enumerate([1,3,5]):
        q={('affine9' if r['w']==9 else r['model']):r['rows'] for r in d['results'] if r['case']==k};rec=[{m:v[i] for m,v in q.items()} for i in range(len(d['xs']))]
        for x,r in zip(d['xs'],rec):assert all(v is None or (v['x']==x and v['truth']==truth[x][j]) for v in r.values())
        audit_group('Sample14',k,ims['Sample14 Reference.tif'].T.copy(),ims[f'Sample14 L{k} Amp0.1.tif'].T.copy(),[(d['y'],x,truth[x][j]) for x in d['xs']],rec,summ,rows)
    print('Sample14',summ['Sample14'],flush=True)
    d=load('sample15_transfer.json');assert sha(blob15)==d['sample_sha256']
    with zipfile.ZipFile(io.BytesIO(blob15)) as z:ims=decode(z)
    for k in range(50,401,50):
        q={('affine9' if r['w']==9 else r['model']):r['rows'] for r in d['results'] if r['case']==k};a=q['affine'];rec=[]
        for i,v in enumerate(a):
            assert all(r[i]['y']==v['y'] and r[i]['truth']==v['truth'] for r in q.values());rec.append({m:r[i]['estimate'] for m,r in q.items()})
        audit_group('Sample15',k,ims['Reference.tif'],ims[f'P200_K{k}_N2.tif'],[(1000,v['y'],v['truth']) for v in a],rec,summ,rows,True)
    print('Sample15',summ['Sample15'],flush=True)
    total={k:sum(s[k] for s in summ.values()) for k in next(iter(summ.values()))};assert total['n']==867 and total['both_fail']==367 and total['replays']==734;assert total['both_valid']+total['one_invalid']+total['both_invalid']==367;assert total['same_sign']+total['opposite_sign']==total['both_valid'];print('TOTAL',total,flush=True)
    args.out.write_text(json.dumps(dict(scope=__doc__,source_sha256=sha(Path(__file__).read_bytes()),inputs=EXPECTED,tolerance=T,summary=summ,total=total,rows=rows),allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
