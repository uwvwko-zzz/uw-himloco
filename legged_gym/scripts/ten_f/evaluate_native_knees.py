"""原 Isaac Gym 固定楼梯验收：前后、左右及斜向上下楼，直接零 yaw 命令。"""
import os, sys, json, math, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT.parent / 'rsl_rl'))
import isaacgym
from isaacgym import gymtorch
import torch, numpy as np
torch.set_num_threads(1)
from legged_gym.envs import *
from legged_gym.ten_f_compat.utils import get_args, task_registry
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--policy', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--trials', type=int, default=4)
parser.add_argument('--deadline', type=float, default=15.)
parser.add_argument('--randomize', action='store_true')
parser.add_argument('--kp', type=float, help='仅验收时覆盖名义 Kp')
parser.add_argument('--kd', type=float, help='仅验收时覆盖名义 Kd')
opts, remaining = parser.parse_known_args()
if opts.trials < 1 or opts.deadline <= 0: parser.error('trials and deadline must be positive')
sys.argv = [sys.argv[0]]+remaining
mode = 'random' if opts.randomize else 'clean'
args = get_args(); args.task = '10f'; args.num_envs = 2*2*8*opts.trials; args.headless = True
args.seed = 42
cfg, _ = task_registry.get_cfgs('10f')
if opts.kp is not None:
    if opts.kp <= 0: parser.error('kp must be positive')
    cfg.control.stiffness = {'joint': opts.kp}
if opts.kd is not None:
    if opts.kd <= 0: parser.error('kd must be positive')
    cfg.control.damping = {'joint': opts.kd}
cfg.env.episode_length_s = opts.deadline+1.
cfg.commands.monitor_stairs = False
cfg.commands.balanced_sampling = False
cfg.terrain.curriculum = True
cfg.commands.curriculum = False; cfg.commands.resampling_time = 100.
cfg.commands.heading_command = False
if mode == 'clean':
    for flag in ['randomize_payload_mass', 'randomize_com_displacement', 'randomize_link_mass', 'randomize_friction', 'randomize_kp', 'randomize_kd', 'randomize_motor_strength', 'randomize_external_disturbance', 'push_robots', 'disturbance', 'delay']:
        setattr(cfg.domain_rand, flag, False)
    cfg.noise.add_noise = False
# Full training DR, including mature external-force curriculum, in random mode.
env, _ = task_registry.make_env('10f', args=args, env_cfg=cfg)
env.cfg.terrain.curriculum = False
if mode != 'clean': env.common_step_counter = cfg.domain_rand.external_disturbance_curriculum_steps
policy = torch.jit.load(str(opts.policy)).to(env.device).eval()
n = env.num_envs; device = env.device
assert [env.gym.get_actor_rigid_body_names(env.envs[0],env.actor_handles[0])[i] for i in env.feet_indices.cpu().tolist()]==['LF_CALF2','RF_CALF2','LB_CALF2','RB_CALF2']
ids = torch.arange(n, device=device)
# 2 heights x ascent/descent x 8 body-relative directions x trials.
height_group = ids // (2*8*opts.trials)
travel_group = (ids // (8*opts.trials)) % 2
body_group = (ids // opts.trials) % 8
level = torch.tensor([5, 7], device=device)[height_group]
terrain_type = torch.where(travel_group == 0, 4, 10)
env.terrain_levels[:] = level; env.terrain_types[:] = terrain_type
env.env_origins[:] = env.terrain_origins[level, terrain_type]
env.reset_idx(ids)
angles = torch.tensor([0., math.pi, -math.pi/2, math.pi/2, -math.pi/4, math.pi/4, -3*math.pi/4, 3*math.pi/4], device=device)[body_group]
if mode == 'clean':
    env.root_states[:, :3] = env.env_origins + torch.tensor([0., 0., .42], device=device)
    env.root_states[:, :2] += (torch.rand(n, 2, device=device)-.5)*.10
    env.root_states[:, 7:] = 0.
    env.dof_pos[:] = env.default_dof_pos + (torch.rand(n, env.num_dof, device=device)-.5)*.04
    env.dof_vel[:] = 0.
else:
    # Stay on the central flat platform; retain training random DOFs and root velocities.
    env.root_states[:, :2] = env.env_origins[:, :2] + (torch.rand(n, 2, device=device)-.5)*.60
angles += (torch.rand(n, device=device)-.5)*.06
env.root_states[:, 3:7] = 0.; env.root_states[:, 5] = torch.sin(angles/2); env.root_states[:, 6] = torch.cos(angles/2)
env.obs_buf[:] = 0.; env.actions[:] = 0.; env.last_actions[:] = 0.; env.last_last_actions[:] = 0.
env.gym.set_actor_root_state_tensor(env.sim, gymtorch.unwrap_tensor(env.root_states))
env.gym.set_dof_state_tensor(env.sim, gymtorch.unwrap_tensor(env.dof_state))
commands = torch.zeros(n, 5, device=device)
commands[:, 0] = .6*torch.cos(angles); commands[:, 1] = -.6*torch.sin(angles); commands[:, 4] = .39
# Measured goal elevation from the actual native height field, not a guessed number of steps.
origin = env.env_origins.cpu().numpy(); ground = env.terrain.height_field_raw
expected = []
for o in origin:
    px, py = ((o[:2]+[3.8, 0.]+cfg.terrain.border_size)/cfg.terrain.horizontal_scale).astype(int)
    expected.append(float(ground[px,py])*cfg.terrain.vertical_scale-float(o[2]))
expected = torch.tensor(expected, device=device)
start = env.root_states[:, :3].clone()
active = torch.ones(n, dtype=torch.bool, device=device); success = torch.zeros_like(active); fall = torch.zeros_like(active)
peak_x = torch.zeros(n, device=device); lateral = torch.zeros_like(peak_x); peak_elevation = torch.zeros_like(peak_x)
seconds = torch.zeros_like(peak_x); success_time = torch.zeros_like(peak_x); yaw_error_max = torch.zeros_like(peak_x)
crossed = torch.zeros(n, dtype=torch.bool, device=device); first_crossing = torch.zeros(n, 6, device=device)
reward_keys = list(env.episode_sums.keys()); previous = {k: env.episode_sums[k].clone() for k in reward_keys}; reward_sum = {k: torch.zeros(n, device=device) for k in reward_keys}
pose_samples=[]
knee_samples=[]
knees=[env.dof_names.index(name) for name in ('FL_calf_joint','FR_calf_joint','RL_calf_joint','RR_calf_joint')]
knee_sign=torch.sign(env.default_dof_pos[0,knees])
knee_limit=torch.where(knee_sign>0,env.dof_pos_limits[knees,0],-env.dof_pos_limits[knees,1])
hip_indices=[env.dof_names.index(name) for name in ('FL_hip_joint','FR_hip_joint','RL_hip_joint','RR_hip_joint')]
outward_sign=torch.tensor([-1.,1.,1.,-1.],device=device)
from isaacgym.torch_utils import quat_rotate_inverse
env.base_quat[:] = env.root_states[:,3:7]
env.base_ang_vel[:] = quat_rotate_inverse(env.base_quat,env.root_states[:,10:13])
env.base_lin_vel[:] = quat_rotate_inverse(env.base_quat,env.root_states[:,7:10])
env.projected_gravity[:] = quat_rotate_inverse(env.base_quat,env.gravity_vec)
env.measured_heights = env._get_heights()
env.commands[:] = commands; env.compute_observations(); obs = env.get_observations()
for step in range(int(opts.deadline/env.dt)):
    env.commands[:] = commands
    with torch.inference_mode(): action = policy(obs)
    result = env.step(action); obs = result[0]; done = result[3].bool(); delta = env.root_states[:, :3]-start
    valid = active & ~done
    peak_x = torch.maximum(peak_x, torch.where(valid, delta[:,0], 0.))
    climbing = valid & (delta[:,0] > .8) & (delta[:,0] < 4.0)
    actual_margin=env.dof_pos[:,knees]*knee_sign-knee_limit
    target_margin=env.joint_pos_target[:,knees]*knee_sign-knee_limit
    knee=torch.cat((actual_margin,target_margin),dim=1)
    knee_samples.append(torch.where(climbing[:,None],knee,torch.full_like(knee,float('nan'))))
    hip=(env.dof_pos-env.default_dof_pos)[:,hip_indices]*outward_sign
    pair=torch.stack(((hip[:,0]+hip[:,1])/2,(hip[:,2]+hip[:,3])/2),dim=1)
    foot_relative=env._foot_centers()-env.root_states[:,None,:3]
    foot_body=quat_rotate_inverse(env.base_quat[:,None,:].expand(-1,4,-1).reshape(-1,4),foot_relative.reshape(-1,3)).reshape(n,4,3)
    width=torch.stack((foot_body[:,0,1]-foot_body[:,1,1],foot_body[:,2,1]-foot_body[:,3,1]),dim=1)
    pose=torch.cat((pair*180/math.pi,width),dim=1)
    pose_samples.append(torch.where(climbing[:,None],pose,torch.full_like(pose,float('nan'))))
    lateral = torch.maximum(lateral, torch.where(climbing, delta[:,1].abs(), 0.))
    peak_elevation = torch.maximum(peak_elevation, torch.where(valid, delta[:,2]*torch.sign(expected), 0.))
    q = env.root_states[:,3:7]
    yaw = torch.atan2(2*(q[:,3]*q[:,2]+q[:,0]*q[:,1]), 1-2*(q[:,1]**2+q[:,2]**2))
    yaw_error = torch.remainder(yaw-angles+math.pi, 2*math.pi)-math.pi
    yaw_error_max = torch.maximum(yaw_error_max, torch.where(climbing, yaw_error.abs(), 0.))
    new_crossing = valid & (delta[:,0]>=3.8) & ~crossed
    first_crossing[new_crossing, :3] = delta[new_crossing]
    first_crossing[new_crossing, 3] = yaw_error[new_crossing]
    first_crossing[new_crossing, 4] = torch.linalg.vector_norm(env.projected_gravity[new_crossing,:2], dim=1)
    first_crossing[new_crossing, 5] = (step+1)*env.dt
    crossed |= new_crossing
    seconds += climbing.float()*env.dt
    for key in reward_keys:
        current = env.episode_sums[key]
        reward_sum[key] += torch.where(climbing, current-previous[key], 0.)
        previous[key] = current.clone()
    goal = valid & (delta[:,0]>=3.8) & (delta[:,1].abs()<.75) & ((delta[:,2]-expected).abs()<.18) & (torch.linalg.vector_norm(env.projected_gravity[:,:2],dim=1)<.5)
    success_time[goal] = (step+1)*env.dt
    success |= goal; fall |= active & done & ~env.time_out_buf.bool(); active &= ~(goal|done)
    if step % 200 == 0: print(mode, 'step', step, 'success', int(success.sum()), 'fall', int(fall.sum()), 'active', int(active.sum()), flush=True)
    if not active.any(): break
names = ['forward','backward','left','right','forward_left','forward_right','backward_left','backward_right']
pose_samples=torch.stack(pose_samples).cpu().numpy()
knee_samples=torch.stack(knee_samples).cpu().numpy()
rows = []
for i in range(n):
    rows.append(dict(id=i, mode=mode, level=int(level[i]), actual_step_height_m=[.16,.20][int(height_group[i])], travel='ascent' if int(travel_group[i])==0 else 'descent', body_direction=names[int(body_group[i])], success=bool(success[i]), fall=bool(fall[i]), peak_x_m=float(peak_x[i]), peak_elevation_m=float(peak_elevation[i]), expected_elevation_m=float(expected[i]), max_lateral_offset_m=float(lateral[i]), max_yaw_error_deg=float(yaw_error_max[i]*180/math.pi), success_time_s=float(success_time[i]) if bool(success[i]) else None, climbing_seconds=float(seconds[i]), first_goal_x_crossing=dict(delta_xyz_m=first_crossing[i,:3].cpu().tolist(), yaw_error_deg=float(first_crossing[i,3]*180/math.pi), tilt_xy=float(first_crossing[i,4]), time_s=float(first_crossing[i,5])) if bool(crossed[i]) else None, climbing_reward_per_s={k:float(reward_sum[k][i]/seconds[i].clamp(min=env.dt)) for k in reward_keys}))
for i,row in enumerate(rows):
    values=pose_samples[:,i];values=values[np.isfinite(values).all(axis=1)]
    row['pose_metrics']=dict(samples=len(values),columns=['front_pair_splay_deg','rear_pair_splay_deg','front_width_m','rear_width_m'],
        mean=values.mean(axis=0).tolist() if len(values) else None,
        p95=np.percentile(values,95,axis=0).tolist() if len(values) else None)
for i,row in enumerate(rows):
    k=knee_samples[:,i];k=k[np.isfinite(k).all(axis=1)]
    row['knee_metrics']=dict(samples=len(k),actual_margin_min_rad=k[:,:4].min(0).tolist() if len(k) else None,
        actual_near_limit_fraction=(k[:,:4]<.1).mean(0).tolist() if len(k) else None,
        target_beyond_limit_fraction=(k[:,4:]<0).mean(0).tolist() if len(k) else None)
summary=[]
for height in [.16,.20]:
    for travel in ['ascent','descent']:
        for name in names:
            group=[r for r in rows if r['actual_step_height_m']==height and r['travel']==travel and r['body_direction']==name]
            summary.append(dict(height=height, travel=travel, body_direction=name, trials=len(group), successes=sum(r['success'] for r in group), falls=sum(r['fall'] for r in group), median_peak_x=float(np.median([r['peak_x_m'] for r in group])), median_max_lateral=float(np.median([r['max_lateral_offset_m'] for r in group]))))
report=dict(scope='Frozen supplied policy in native Isaac Gym, 5ms physics/50Hz RL, native pyramidal stairs. Travel along world+x with eight body-relative command directions; zero yaw-rate and NO heading correction. Goal3.8m, corridor+/-0.75m, actual native goal elevation+/-0.18m and upright. Deadline and trial count are recorded separately. Clean mode has small initial position/joint/yaw perturbations; random mode retains configured training DR/noise/delay and mature external disturbances, but constrains initial XY to central+/-0.3m. Metrics and reward contributions are restricted to x-progress0.8to4.0m. Body-direction testing does not test all world approach directions or turning. Random mode enables configured actor observation noise, delay, physical randomization and mature external disturbances.',mode=mode,policy=str(opts.policy.resolve()),deadline_s=opts.deadline,trials_per_group=opts.trials,foot_body_names=[env.gym.get_actor_rigid_body_names(env.envs[0], env.actor_handles[0])[i] for i in env.feet_indices.cpu().tolist()],summary=summary,rows=rows)
report['control'] = {'kp_per_joint': env.p_gains.cpu().tolist(), 'kd_per_joint': env.d_gains.cpu().tolist(), 'physics_dt_s': cfg.sim.dt, 'policy_period_s': env.dt, 'action_scale': cfg.control.action_scale}
path=opts.output; path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(report,indent=2)+'\n')
print('REPORT',str(path),flush=True)
for h in [.16,.20]:
    for t in ['ascent','descent']:
        group=[s for s in summary if s['height']==h and s['travel']==t]
        print(h,t,[(s['body_direction'],s['successes'],s['falls']) for s in group],flush=True)
env.gym.destroy_sim(env.sim)
