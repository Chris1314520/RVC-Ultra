"""Synthetic differential checks and alternating benchmarks (no audio/models needed)."""
from argparse import ArgumentParser
import json
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from infer.vc import native_accel as accel

parser = ArgumentParser(description=__doc__)
parser.add_argument("--verify-only", action="store_true")
args = parser.parse_args()
assert accel._library() is not None, "Rust sidecar not loaded"
rng = np.random.default_rng(1729)


def baseline_mix(v, ids, w):
    return np.sum(v[ids] * w[..., None], axis=1)


def baseline_split(a, padded, win, center, query):
    sums = np.zeros_like(a)
    for i in range(win):
        sums += np.abs(padded[i:i-win])
    result = []
    for t in range(center,a.size,center):
        r = sums[t-query:t+query]
        result.append(t - query + np.where(r == r.min())[0][0])
    return result


def make_retrieval(dim, frames, table_rows=16_384):
    vectors = rng.normal(size=(table_rows,dim)).astype(np.float32)
    ids = rng.integers(0,table_rows,size=(frames,8),dtype=np.int64)
    score = rng.uniform(.02,3.0,size=(frames,8)).astype(np.float32)
    weights = np.square(1 / score)
    weights /= weights.sum(axis=1,keepdims=True)
    return vectors,ids,weights


pairs = 0
max_abs_error = 0.
half_differences = 0
for d in (256,768):
    for n in (1,2,7,14,32,65,255,511,1500):
        for _ in range(5):
            v,ids,w = make_retrieval(d,n,table_rows=1280)
            want = baseline_mix(v,ids,w)
            got = accel.weighted_mix(v,ids,w)
            np.testing.assert_array_equal(got,want)
            max_abs_error = max(max_abs_error,float(np.max(np.abs(got-want))))
            half_differences += int(np.count_nonzero(got.astype(np.float16)!=want.astype(np.float16)))
            pairs += 1
for variant in range(8):
    v,ids,w = make_retrieval(256,8,32)
    if variant == 0:
        ids[2,0] = -1
    elif variant == 1:
        w[1,2] = np.nan
    elif variant == 2:
        v = v[::-1]
    elif variant == 3:
        w = w.astype(np.float64)
    elif variant == 4:
        ids = ids.astype(np.int32)
    elif variant == 5:
        ids = ids[:0]
        w = w[:0]
    elif variant == 6:
        ids = ids[:,:4]
        w = w[:,:4]
    else:
        v[0,0] = np.nan
        ids[0,0] = 0
    np.testing.assert_array_equal(accel.weighted_mix(v,ids,w),baseline_mix(v,ids,w))
    pairs += 1
v, ids, w = make_retrieval(256,3,32)
ids[1,2]=32
try:
    accel.weighted_mix(v,ids,w)
except IndexError:
    pairs += 1
else:
    raise AssertionError("out-of-bounds ID should follow NumPy")

split_cases = 0
for win in (2,4,8,160):
    for center, query in ((64,7),(480,110),(800,200),(2048,100)):
        for n in (center-1,center,center+1,2*center+3,5*center+13):
            for mode in range(5):
                if mode==0: a=rng.standard_normal(n)
                elif mode==1: a=np.zeros(n)
                elif mode==2: a=np.tile([-.2,.2,0.,.5,-.5],(n+4)//5)[:n]
                elif mode==3: a=np.full(n,-0.0)
                else: a=rng.normal(size=n).astype(np.float32)
                padded=np.pad(a,(win//2,win//2),mode='reflect')
                assert accel.split_points(a,padded,win,center,query)==baseline_split(a,padded,win,center,query)
                split_cases += 1
summary={
    "platform":platform.platform(),"numpy":np.__version__,
    "retrieval_checks":pairs,"split_checks":split_cases,
    "max_abs_error":max_abs_error,"fp16_differences":half_differences,
}


def bench(a,b,repeat=21,inner=1):
    for _ in range(4):
        a(); b()
    measurements=[[],[]]
    for t in range(repeat):
        for j in (0,1) if t%2==0 else (1,0):
            f=(a,b)[j]
            start=perf_counter_ns()
            for _ in range(inner):
                f()
            measurements[j].append((perf_counter_ns()-start)/1e6/inner)
    old,new=map(statistics.median,measurements)
    return {"numpy_ms":round(old,5),"rust_ms":round(new,5),"speedup":round(old/new,3)}


if not args.verify_only:
    benches={}
    for d,n in ((256,8),(768,16),(768,1500),(768,2250)):
        v,ix,w=make_retrieval(d,n)
        benches[f"retrieval_{d}d_{n}frames"]={
            **bench(lambda:baseline_mix(v,ix,w),lambda:accel.weighted_mix(v,ix,w),inner=100 if n<20 else 1),
            "numpy_two_gather_temporaries_bytes":n*8*d*4*2,
            "rust_output_bytes":n*d*4,
        }
    for seconds in (90,180):
        a=rng.standard_normal(seconds*16000)
        p=np.pad(a,(80,80),mode='reflect')
        for query,center in ((80000,480000),(96000,608000)):
            want=baseline_split(a,p,160,center,query)
            assert accel.split_points(a,p,160,center,query)==want
            benches[f"split_{seconds}s_query{query//16000}s_center{center//16000}s"]={
                **bench(lambda:baseline_split(a,p,160,center,query),lambda:accel.split_points(a,p,160,center,query),repeat=9),
                "numpy_accumulator_bytes":a.size*8,
                "rust_accumulator_bytes":2*query*8,
            }
    summary["benchmarks"]=benches
print(json.dumps(summary,indent=2))
