import json,glob,os,sys
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
def f(d):
    r=json.load(open(d+"/run.json")); S=r["steps"]
    dur=[s["returned"]-s["started"] for s in S]
    exp=[0.0163+0.000125*sum(n for _,n in s["scheduled"])+0.00035*sum(1 for _,n in s["scheduled"] if n==0) for s in S]
    st=[i for i in range(len(S)) if dur[i]-exp[i]>0.05]
    iv=[(S[i]["started"],S[i]["returned"]) for i in st]
    tb={q["name"]:(q["tbt_target"],q["slo_class"]) for q in r["requests"]}
    last={};late=in_stall=n=0;ls=set();lx=set();cl=defaultdict(lambda:[0,0,0])
    for e in r["events"]:
        k=e["name"];t=e["time"]
        if k in last:
            n+=1;T,c=tb[k];cl[c][0]+=1
            if t-last[k]>T:
                late+=1;ls.add(k);cl[c][1]+=1
                if any(a<t and b>last[k] for a,b in iv): in_stall+=1
                else: lx.add(k);cl[c][2]+=1
        last[k]=t
    return dict(run=os.path.basename(d),stalls=[(i,round(S[i]["started"]-r["t0"],1),round(dur[i],3),sum(1 for _,m in S[i]["scheduled"] if m==0),round(S[i]["schedule_seconds"],4), sum(len(s["scheduled"]) for s in S[:i])) for i in st],gaps=n,late=late,late_in_stall=in_stall,late_streams=len(ls),late_streams_no_stall=len(lx),classes=dict(cl))
if __name__=="__main__":
    D=[d for d in sorted(glob.glob(sys.argv[1]+"/*__s20[123]")) if os.path.isdir(d)]
    with ProcessPoolExecutor(3) as p:
        for x in p.map(f,D): print(json.dumps(x))
