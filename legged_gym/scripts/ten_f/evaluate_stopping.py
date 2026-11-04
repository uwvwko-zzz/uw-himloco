"""Server-only frozen-policy stop transitions on stairs, slopes and rough terrain."""
import argparse
import json
import math
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT.parent/'rsl_rl'))
import isaacgym
from isaacgym import gymtorch
from isaacgym.torch_utils import quat_rotate_inverse
import torch
import numpy as np
from legged_gym.envs import *
from legged_gym.ten_f_compat.utils import get_args, task_registry

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--policy', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--trials', type=int, default=3)
parser.add_argument('--randomize', action='store_true')
opts, remaining = parser.parse_known_args()
assert opts.trials > 0
sys.argv = [sys.argv[0]]+remaining
torch.set_num_threads(1)
cases = [('up16',5,4),('down16',5,10),('up20',7,4),('down20',7,10),
         ('slope',5,0),('rough_slope',5,2),('debris',5,16),('bumps',5,18)]
directions = ['forward','backward','left','right']
args = get_args(); args.task='10f'; args.headless=True; args.seed=42
args.num_envs=len(cases)*len(directions)*opts.trials
cfg,_ = task_registry.get_cfgs('10f')
cfg.env.episode_length_s=19.
cfg.commands.balanced_sampling=False; cfg.commands.heading_command=False
cfg.commands.curriculum=False; cfg.commands.resampling_time=100.
if not opts.randomize:
    for flag in ('randomize_payload_mass','randomize_com_displacement','randomize_link_mass',
                 'randomize_friction','randomize_kp','randomize_kd','randomize_motor_strength',
                 'randomize_external_disturbance','push_robots','disturbance','delay'):
        setattr(cfg.domain_rand,flag,False)
    cfg.noise.add_noise=False
env,_=task_registry.make_env('10f',args=args,env_cfg=cfg)
env.cfg.terrain.curriculum=False
if opts.randomize:
    env.common_step_counter=cfg.domain_rand.external_disturbance_curriculum_steps
n,device=env.num_envs,env.device
ids=torch.arange(n,device=device)
case_index=ids//(4*opts.trials);direction_index=(ids//opts.trials)%4;trial_index=ids%opts.trials
levels=torch.tensor([v[1] for v in cases],device=device)[case_index]
types=torch.tensor([v[2] for v in cases],device=device)[case_index]
env.terrain_levels[:]=levels;env.terrain_types[:]=types
env.env_origins[:]=env.terrain_origins[levels,types]
env.reset_idx(ids)
angles=torch.tensor([0.,math.pi,-math.pi/2,math.pi/2],device=device)[direction_index]
angles+=(torch.rand(n,device=device)-.5)*.06
env.root_states[:,:3]=env.env_origins+torch.tensor([0.,0.,.42],device=device)
env.root_states[:,:2]+=(torch.rand(n,2,device=device)-.5)*(.6 if opts.randomize else .1)
if not opts.randomize:
    env.root_states[:,7:]=0.
    env.dof_pos[:]=env.default_dof_pos+(torch.rand(n,env.num_dof,device=device)-.5)*.04
    env.dof_vel[:]=0.
env.root_states[:,3:7]=0.;env.root_states[:,5]=torch.sin(angles/2);env.root_states[:,6]=torch.cos(angles/2)
env.gym.set_actor_root_state_tensor(env.sim,gymtorch.unwrap_tensor(env.root_states))
env.gym.set_dof_state_tensor(env.sim,gymtorch.unwrap_tensor(env.dof_state))
env.base_quat[:]=env.root_states[:,3:7]
env.base_lin_vel[:]=quat_rotate_inverse(env.base_quat,env.root_states[:,7:10])
env.base_ang_vel[:]=quat_rotate_inverse(env.base_quat,env.root_states[:,10:13])
env.projected_gravity[:]=quat_rotate_inverse(env.base_quat,env.gravity_vec)
env.measured_heights=env._get_heights()
env.obs_buf[:]=0.;env.actions[:]=0.;env.last_actions[:]=0.;env.last_last_actions[:]=0.
commands=torch.zeros(n,5,device=device)
commands[:,0]=.6*torch.cos(angles);commands[:,1]=-.6*torch.sin(angles);commands[:,4]=.39
env.commands[:]=commands;env.compute_observations();obs=env.get_observations()
policy=torch.jit.load(str(opts.policy)).to(device).eval()
start=env.root_states[:,:3].clone()
active=torch.ones(n,dtype=torch.bool,device=device)
stopped=torch.zeros_like(active);fall=torch.zeros_like(active);finished=torch.zeros_like(active)
stop_tick=torch.full((n,),-1,device=device,dtype=torch.long)
stop_xyz=torch.zeros((n,3),device=device)
stop_distance=1.55+.5*trial_index/max(1,opts.trials-1)
drift=torch.zeros(n,device=device);peak_x=torch.zeros(n,device=device)
samples=[]
hips=[env.dof_names.index(name) for name in ('FL_hip_joint','FR_hip_joint','RL_hip_joint','RR_hip_joint')]
for step in range(round(18./env.dt)):
    # Change only the newest command frame; preserve the real proprioceptive
    # history. The command switch is visible before the next policy inference.
    new=active & ~stopped & (env.root_states[:,0]-start[:,0]>=stop_distance)
    stop_tick[new]=step;stop_xyz[new]=env.root_states[new,:3];stopped|=new
    commands[stopped,:3]=0.
    env.commands[:]=commands;obs[:,:3]=commands[:,:3]*env.commands_scale
    with torch.inference_mode(): action=policy(obs)
    result=env.step(action)
    obs=result[0];done=result[3].bool();valid=active & ~done
    elapsed=(step+1-stop_tick)*env.dt
    peak_x=torch.maximum(peak_x,torch.where(valid,env.root_states[:,0]-start[:,0],0.))
    drift=torch.maximum(drift,torch.where(valid & stopped,
                        torch.norm(env.root_states[:,:2]-stop_xyz[:,:2],dim=1),0.))
    settled=valid & stopped & (elapsed>=3.) & (elapsed<=5.+env.dt/2)
    dq=(env.dof_pos-env.default_dof_pos)*180/math.pi
    outward=dq[:,hips]*torch.tensor([-1.,1.,1.,-1.],device=device)
    metric=torch.stack((torch.norm(env.base_lin_vel[:,:2],dim=1),
        torch.norm(env.base_ang_vel,dim=1),torch.norm(env.projected_gravity[:,:2],dim=1),
        (env.support_stable.sum(dim=1)>=2).float(),dq.abs().mean(dim=1),dq.abs().max(dim=1).values,
        (outward[:,0]+outward[:,1])/2,(outward[:,2]+outward[:,3])/2,
        (env.contact_forces[:,env.feet_indices,2]>5.).float().sum(dim=1),
        env.sole_gap.abs().mean(dim=1)),dim=1)
    samples.append(torch.where(settled[:,None],metric,torch.full_like(metric,float('nan'))))
    finish=valid & stopped & (elapsed>=5.)
    finished|=finish;fall|=active & done & ~env.time_out_buf.bool()
    active&=~(done|finish)
    if not active.any():break
data=torch.stack(samples).cpu().numpy();rows=[]
for i in range(n):
    a=data[:,i];a=a[np.isfinite(a).all(axis=1)]
    m=a.mean(0).tolist() if len(a) else None
    enough=len(a)>=round(1.9/env.dt)
    # A 20cm/30cm staircase has a 34-degree incline. The flat/landing 30-degree
    # tilt gate would reject an otherwise stationary body aligned with stairs.
    # Keep a 45-degree review envelope here; report support validity separately
    # from measured motion because merged calf contact is not a sole sensor.
    stopped_stably=bool(finished[i] and not fall[i] and enough and m[0]<=.05
                       and m[1]<=.15 and a[:,2].max()<=math.sin(math.pi/4) and drift[i]<=.25)
    support_verified=bool(enough and m[3]>=.95)
    passed=stopped_stably and support_verified
    rows.append(dict(case=cases[int(case_index[i])][0],direction=directions[int(direction_index[i])],
        trial=int(trial_index[i]),stop_distance_m=float(stop_distance[i]),stop_reached=bool(stopped[i]),
        held_five_seconds=bool(finished[i]),fall=bool(fall[i]),passed=passed,
        motion_stability_passed=stopped_stably,support_verified=support_verified,
        peak_progress_m=float(peak_x[i]),max_drift_after_command_m=float(drift[i]),
        settled_samples=len(a),settled_mean=m,settled_p95=np.percentile(a,95,axis=0).tolist() if len(a) else None))
report=dict(policy=str(opts.policy),randomized=opts.randomize,
    scope='Native generated terrain, world+x travel at 0.6m/s in four body directions. Stop after 1.55..2.05m; hold zero command for five seconds. Metrics use seconds3..5 after stop. No default-angle gate on uneven terrain. Not a traversal test.',
    columns=['xy_speed_m_s','angular_speed_rad_s','tilt_xy','two_or_more_stable_support','mean_joint_default_error_deg','max_joint_default_error_deg','front_pair_splay_deg','rear_pair_splay_deg','calf_bodies_vertical_force_over5N','mean_absolute_sole_gap_m'],
    limits=dict(mean_xy_speed_m_s=.05,mean_angular_speed_rad_s=.15,two_support_fraction=.95,max_tilt_xy=math.sin(math.pi/4),max_drift_m=.25),
    rows=rows)
opts.output.parent.mkdir(parents=True,exist_ok=True)
opts.output.write_text(json.dumps(report,indent=2)+'\n')
for name,_,_ in cases:
    group=[r for r in rows if r['case']==name]
    print(name,'passed',sum(r['passed'] for r in group),'/',len(group),'fell',sum(r['fall'] for r in group),'stop_reached',sum(r['stop_reached'] for r in group),flush=True)
env.gym.destroy_sim(env.sim)
