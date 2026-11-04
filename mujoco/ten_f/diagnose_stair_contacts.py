"""Single-thread server diagnostic; sampled contacts are proxies, not reward attribution."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np,torch,mujoco
from sim2sim import Simulation,load_policy,load_config
p=argparse.ArgumentParser();p.add_argument('--onnx',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
torch.set_num_threads(1);cfg=load_config(a.onnx);cfg['goal_distance_m']=4.5;pol=load_policy(a.onnx);results=[]
for height in [.15,.20]:
 for seed in [10000,10001,20000]:
  s=Simulation(height,pol,cfg,seed);s.collect_effort=True
  feet=[mujoco.mj_name2id(s.model,mujoco.mjtObj.mjOBJ_GEOM,n+'_geom_1') for n in ['LF_FOOT2','RF_FOOT2','LB_FOOT2','RB_FOOT2']]
  rows=[];events=[[] for _ in feet];last=np.ones(4,dtype=bool);off=np.zeros(4);success_at=None
  for k in range(750):
   s.step();pos=s.data.geom_xpos[feet].copy();forces=np.zeros((4,3));wall=np.zeros(4,dtype=bool)
   for ci in range(s.data.ncon):
    c=s.data.contact[ci]
    for i,g in enumerate(feet):
     if g in (c.geom1,c.geom2):
      w=np.zeros(6);mujoco.mj_contactForce(s.model,s.data,ci,w);f=c.frame.reshape(3,3).T@w[:3];forces[i]+=np.abs(f)
      if abs(c.frame[2])<.5 and np.linalg.norm(f)>10:wall[i]=True
   contact=forces[:,2]>5
   for i in range(4):
    if not contact[i]:off[i]+=.02
    if contact[i] and not last[i] and off[i]>=.04:events[i].append([float(s.data.time),*pos[i].tolist()])
    if contact[i]:off[i]=0
   rows.append(dict(t=float(s.data.time),base=s.data.qpos[:3].tolist(),gravity=s.gravity().tolist(),feet=pos.tolist(),force=forces.tolist(),wall=wall.tolist(),q=s.data.qpos[s.qadr].tolist()))
   last=contact
   if s.success() and success_at is None:success_at=float(s.data.time)
   if s.failed() or s.data.qpos[0]>4.7:break
  repeat=[]
  for ev in events:
   pairs=[(x,y) for x,y in zip(ev[:-1],ev[1:]) if x[0]>2 and .8<x[1]<4.5]
   repeat.append(dict(landings=len(pairs),low_progress=sum(abs(x[1]-y[1])<.08 and abs(x[3]-y[3])<.04 for x,y in pairs)))
  selected=[r for r in rows if 1.3<r['base'][0]<4.2]
  summary=dict(height=height,seed=seed,end=rows[-1]['base'],duration=rows[-1]['t'],success_at=success_at,fell=bool(s.failed()),landing_pairs=repeat,effort=s.effort_metrics())
  targets=np.asarray(s.effort_targets)+s.default
  limits=s.model.jnt_range[s.ids]
  target_error=np.maximum(limits[:,0]-targets,0)+np.maximum(targets-limits[:,1],0)
  summary.update(target_limit_violation_fraction=float(np.mean(target_error>0)),
                 target_limit_peak_excess_rad=float(target_error.max()))
  if selected:
   g=np.array([r['gravity'] for r in selected]);roll=np.rad2deg(np.arctan2(-g[:,1],-g[:,2]));q=np.array([r['q'] for r in selected]);lo=s.model.jnt_range[s.ids,0];hi=s.model.jnt_range[s.ids,1]
   summary.update(roll_p95=float(np.percentile(abs(roll),95)),roll_peak=float(max(abs(roll))),wall_fraction=np.mean([r['wall'] for r in selected],axis=0).tolist(),joint_limit_margin_min_rad=np.minimum(q-lo,hi-q).min(axis=0).tolist())
  results.append(dict(summary=summary,events=events,trace=rows));print(json.dumps(summary),flush=True)
a.output.parent.mkdir(parents=True,exist_ok=True)
a.output.write_text(json.dumps(dict(policy_sha256=hashlib.sha256(a.onnx.read_bytes()).hexdigest(),config=cfg,trials=results)))
a.output.with_name(a.output.stem+'_summary.json').write_text(json.dumps([r['summary'] for r in results],indent=2))
