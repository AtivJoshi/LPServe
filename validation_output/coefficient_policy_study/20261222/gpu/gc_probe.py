import gc,sys,time
sys.path[:0]=["scripts","."]
import coefficient_policy_replay as cpr, fixed_load_study as fls, virtual_time_replay as vtr
P=time.perf_counter;log=[];t=[0]
def cb(ph,info):
    if ph=="start": t[0]=P()
    elif info["generation"]==2: log.append((round(P()-t[0],3),n[0]))
gc.callbacks.append(cb);n=[0]
w=cpr.build_workload(dict(num_requests=200,rate=4.5,prompt_range=[128,512],output_range=[128,384],ttft_range=[.2,1.],tbt_range=[.08,.8]),201)
def on(engine):
    f=engine.scheduler.schedule
    def g(*a,**k): n[0]+=1; return f(*a,**k)
    engine.scheduler.schedule=g
opt=cpr.NAMED_ARMS[sys.argv[1]]
vtr.replay(fls.policy_config(chunk_size=256,max_num_seqs=128,**opt),w,on_engine=on)
print(sys.argv[1],"decisions",n[0],"full collections (pause s, at decision):",log[-6:], len(log))
