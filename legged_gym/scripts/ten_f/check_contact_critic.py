"""Server-only contact/critic regression checks, plus real physics inference."""
import json,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT.parent/'rsl_rl'))
import isaacgym
import torch
from legged_gym.envs import LeggedRobot,TenFRobot
from legged_gym.ten_f_compat.utils import get_args,task_registry

torch.set_num_threads(1)
args=get_args();args.task='10f';args.headless=True;args.num_envs=32
cfg,ppo=task_registry.get_cfgs('10f');cfg.terrain.max_init_terrain_level=0
cfg.domain_rand.randomize_external_disturbance=False
e,cfg=task_registry.make_env('10f',args=args,env_cfg=cfg)
assert ppo.runner.num_steps_per_env==32
for name in ('_reward_stand_four_feet','_reward_stand_orientation','_reward_action_rate','_reward_smoothness','_reward_torques','_reward_default_pos_linear'):
 assert getattr(TenFRobot,name) is getattr(LeggedRobot,name),name
assert cfg.control.action_scale==.25 and cfg.control.stiffness=={'joint':80.} and cfg.control.damping=={'joint':2.}
assert torch.all(e.torque_limits==120.)
assert cfg.rewards.scales.torques==-5e-6 and cfg.rewards.scales.torque_limits==-.01
assert cfg.rewards.scales.action_rate==-.015 and cfg.rewards.scales.smoothness==-.025
assert torch.all(e._compute_torques(torch.full_like(e.actions,10000.)).abs()<=120.)
e.reset()
from check_hip_abduction import verify_hip_abduction
hip_report = verify_hip_abduction(e)
from check_hip_abduction import verify_stair_contact_rewards
impact_report = verify_stair_contact_rewards(e)
# Sampler coverage and effective commands, including ordinary movement-to-stop
# transitions. Sampling is independent of terrain type and existing episode.
all_ids=torch.arange(e.num_envs,device=e.device)
histogram=torch.zeros(5,device=e.device)
by_terrain=torch.zeros(cfg.terrain.num_cols,5,device=e.device)
move_to_park=0
for _ in range(512):
 previous_mode=e.command_mode.clone()
 e._resample_commands(all_ids)
 mode=e.command_mode
 histogram+=torch.bincount(mode,minlength=5)
 by_terrain+=torch.bincount(e.terrain_types*5+mode,minlength=cfg.terrain.num_cols*5).reshape(-1,5)
 move_to_park+=int(((previous_mode!=1)&(mode==1)).sum())
 park=mode==1;side=mode==2;turn=mode==3;forward=mode==4
 assert torch.all(e.commands[park,:3]==0.)
 assert torch.all(e.commands[park,4]==cfg.commands.standing_height)
 assert torch.all(e.commands[side,0]==0.) and torch.all(e.commands[side,2]==0.)
 assert torch.all((e.commands[side,1].abs()>=.1)&(e.commands[side,1].abs()<=1.))
 assert torch.all(e.commands[turn,:2]==0.)
 assert torch.all((e.commands[turn,2].abs()>=.2)&(e.commands[turn,2].abs()<=1.))
 assert torch.all(e.commands[forward,1:3]==0.)
fractions=histogram/histogram.sum()
expected=torch.tensor(cfg.commands.mode_probabilities,device=e.device)
assert torch.all((fractions-expected).abs()<.02),fractions
populated=by_terrain.sum(dim=1)>0
assert torch.all((by_terrain[populated]/by_terrain[populated].sum(dim=1,keepdim=True)-expected).abs()<.08)
assert move_to_park>0
# Base heading conversion must never overwrite a parking or direct-rate mode.
e.episode_length_buf[:]=1
e.command_mode[:]=all_ids%5
e.commands[:,:3]=0.
e.commands[:,3]=1.5
e.sampled_yaw_rate[:]=0.;e.sampled_yaw_rate[e.command_mode==3]=.4
e.commands[e.command_mode==2,1]=.5;e.commands[e.command_mode==4,0]=.6
e._post_physics_step_callback()
assert torch.all(e.commands[e.command_mode==1,:3]==0.)
assert torch.all(e.commands[e.command_mode==2,2]==0.)
assert torch.all(e.commands[e.command_mode==3,2]==.4)
assert torch.all(e.commands[e.command_mode==4,2]==0.)
# External native evaluation commands remain untouched with sampling disabled.
e.cfg.commands.balanced_sampling=False;e.cfg.commands.heading_command=False
e.commands[:,:3]=torch.tensor([.4,.2,.3],device=e.device)
manual=e.commands.clone();e._post_physics_step_callback();assert torch.equal(e.commands,manual)
e.cfg.commands.balanced_sampling=True;e.cfg.commands.heading_command=True
e.reset()
# Parking values must be exactly the original values for arbitrary joint poses.
# Test pure turns, translations, diagonals, deadbands and their boundaries.
saved_commands=e.commands.clone();saved_positions=e.dof_pos.clone()
e.dof_pos[:]=e.default_dof_pos+torch.rand_like(e.dof_pos)*.4+.05
e.commands[:,:3]=0.
assert torch.equal(e._reward_hip_mirror_symmetry(),LeggedRobot._reward_hip_mirror_symmetry(e))
assert torch.equal(e._reward_stand_still(),LeggedRobot._reward_stand_still(e))
command_cases=[([0.,0.,0.],True),([0.,0.,.4],False),([0.,0.,-.4],False),
               ([.6,0.,0.],False),([-.6,0.,0.],False),([0.,.6,0.],False),
               ([0.,-.6,0.],False),([.4,.4,.2],False),([.05,0.,.05],True),
               ([.1,0.,0.],False),([0.,0.,.1],False)]
for command,parked in command_cases:
 e.commands[:,:3]=torch.tensor(command,device=e.device)
 hip=e._reward_hip_mirror_symmetry();pose=e._reward_stand_still()
 if parked:
  assert torch.equal(hip,LeggedRobot._reward_hip_mirror_symmetry(e)),command
  assert torch.equal(pose,LeggedRobot._reward_stand_still(e)),command
 else:
  assert torch.all(hip==0.) and torch.all(pose==0.),command
 # Turning/motion still pays the unchanged general posture regularizer.
 assert torch.all(e._reward_default_pos_linear()>0.)
e.commands[:]=saved_commands;e.dof_pos[:]=saved_positions
saved_actions=e.actions.clone()
e.commands[:,:3]=0.;e.commands[:,0]=.6
e.actions[:]=0.;e.dof_pos[:]=e.default_dof_pos
assert torch.all(e._reward_joint_target_limits()==0.)
assert torch.all(e._reward_dof_pos_limits()==0.)
for j,side in ((2,0),(5,1),(8,0),(11,1)):
 limit=e.dof_pos_limits[j,side]
 sign=-1. if side==0 else 1.
 e.actions[:]=0.
 e.actions[:,j]=(limit+sign*.1-e.default_dof_pos[0,j])/cfg.control.action_scale
 low=e._reward_joint_target_limits().clone()
 assert torch.all(low>0.)
 e.actions[:,j]=(limit+sign*.2-e.default_dof_pos[0,j])/cfg.control.action_scale
 assert torch.all(e._reward_joint_target_limits()>low)
 e.dof_pos[:]=e.default_dof_pos;e.dof_pos[:,j]=limit+sign*.1
 assert torch.all(e._reward_dof_pos_limits()>0.)
 e.commands[:,:3]=0.
 assert torch.all(e._reward_joint_target_limits()==0.) and torch.all(e._reward_dof_pos_limits()==0.)
 e.commands[:,0]=-.6
 assert torch.all(e._reward_joint_target_limits()>low)
e.actions[:]=saved_actions;e.commands[:]=saved_commands;e.dof_pos[:]=saved_positions
# Parking height remains bit-identical; forward/backward/strafe use the same
# tighter response to a 3.5cm error, including over raised terrain references.
get_heights=e._get_base_heights
support_heights=e._support_ground_height
e._support_ground_height=lambda feet: torch.zeros(feet.shape[:2],device=e.device)
e._get_base_heights=lambda: e.commands[:,4]-.035
e.commands[:,:3]=0.
assert torch.equal(e._reward_base_height(),LeggedRobot._reward_base_height(e))
for command in ([.6,0.,0.],[-.6,0.,0.],[0.,.6,0.]):
 e.commands[:,:3]=torch.tensor(command,device=e.device)
 assert torch.all(e._reward_base_height()<LeggedRobot._reward_base_height(e))
 assert torch.allclose(e._reward_base_height(),torch.full((e.num_envs,),.7827045,device=e.device),atol=1e-5)
flat_height_reward=e._reward_base_height().clone()
e._support_ground_height=lambda feet: torch.tensor([[0.,0.,.2,.2]],device=e.device).expand(e.num_envs,-1)
assert torch.all(e._reward_base_height()>flat_height_reward)
e.commands[:,:3]=0.
assert torch.equal(e._reward_base_height(),LeggedRobot._reward_base_height(e))
e._support_ground_height=support_heights
e._get_base_heights=get_heights
e.commands[:]=saved_commands
# Floor support, wall with upward friction, air, and sliding floor support.
f=torch.tensor([[[0.,0.,100.],[50.,0.,15.],[0.,0.,0.],[30.,0.,100.]]],device=e.device)
g=torch.tensor([[0.,-.15,.10,0.]],device=e.device)
v=torch.zeros((1,4,3),device=e.device);v[0,3,0]=.6
support,wall=e._classify_foot_contacts(f,g,v)
assert support.tolist()==[[True,False,False,True]]
assert wall.tolist()==[[False,True,False,False]]
# Same phase, higher excessive lift must be penalized more; a top-surface
# stance must not be told to lift just because the next stair is ahead.
e.commands[:,:2]=torch.tensor([.6,0.],device=e.device)
e.support_raw[:]=False;e.wall_hit[:]=False;e.path_ground[:]=0.;e.takeoff_ground[:]=0.
e.swing_time[:]=.1
e.sole_positions[:,:,2]=.002+cfg.asset.foot_radius
low_swing=e._reward_foot_clearance().clone()
e.sole_positions[:,:,2]=.03+cfg.asset.foot_radius
low=e._reward_foot_clearance().clone()
assert torch.all(low_swing>low)
e.commands[:,0]=-.6
assert torch.equal(e._reward_foot_clearance(),low)
e.commands[:,0]=.6
e.sole_positions[:,:,2]=.15+cfg.asset.foot_radius
high=e._reward_foot_clearance().clone();assert torch.all(high>low)
e.path_ground[:]=.2;e.takeoff_ground[:]=0.;e.sole_positions[:,:,2]=.05+cfg.asset.foot_radius;e.wall_hit[:]=True
blocked=e._reward_foot_clearance().clone();assert torch.all(blocked>0.)
e.support_raw[:]=True;e.wall_hit[:]=False
assert torch.all(e._reward_foot_clearance()==0.)
# All new shaping terms are identically zero for a zero command.
e.commands[:,:3]=0.;e.wall_time[:]=1.;e.landing_event[:]=1.;e.sole_velocities[:]=1.
for name in ('foot_clearance','wall_contact','foothold_landing','foot_slip'):
 assert torch.all(getattr(e,'_reward_'+name)()==0.),name
# Normal and terminal buffers share a fixed schema, preserving HIM's velocity
# target at [46:49]. New foot channels are appended, never inserted there.
e.reset();e.reset_idx(torch.arange(e.num_envs,device=e.device));e.compute_observations()
assert e.obs_buf.shape==(32,276) and e.privileged_obs_buf.shape==(32,267)
ids=torch.tensor([0,3],device=e.device)
assert e.compute_termination_observations(ids).shape==(2,267)
assert e.compute_termination_observations(ids[:0]).shape==(0,267)
assert torch.equal(e.privileged_obs_buf[:,46:49],e.base_lin_vel*e.obs_scales.lin_vel)
assert torch.all(e.privileged_obs_buf[:,-28:]==0.)
e.add_noise=False;e.compute_observations();clean=e.obs_buf[:,:46].clone()
e.add_noise=True;e.compute_observations();noisy=e.obs_buf[:,:46].clone()
assert (clean[:,3:33]-noisy[:,3:33]).abs().max()>0
assert torch.equal(clean[:,:3],noisy[:,:3]) and torch.equal(clean[:,33:],noisy[:,33:])
e.compute_observations();assert torch.equal(e.obs_buf[:,46:92],noisy)
# A synthetic, geometrically supported step landing gives one event only.
# The first environment is level-zero smooth terrain, at ground z=0.
original_centers=e._foot_centers
fake=original_centers().clone();fake[0,:,:2]=e.env_origins[0,:2];fake[0,:,2]=cfg.asset.foot_radius
e._foot_centers=lambda:fake
b=e.rigid_body_states.view(e.num_envs,e.num_bodies,13);b[:,:,7:13]=0.
e.contact_forces[0,e.feet_indices]=torch.tensor([0.,0.,100.],device=e.device)
e.commands[0,:2]=torch.tensor([.6,0.],device=e.device)
e.base_quat[0]=torch.tensor([0.,0.,0.,1.],device=e.device)
e.foot_feature_valid[0]=True;e.takeoff_ground[0]=-.2;e.takeoff_positions[0]=fake[0];e.takeoff_positions[0,:,0]-=.1
e.landing_pending[0]=True;e.support_time[0]=0.;e.support_stable[0]=False;e.swing_time[0]=.1
landings=0.
for _ in range(10):
 e._update_foot_state();landings+=e.landing_event[0].sum().item()
assert landings==4.,landings
# Stale forces/velocities must be masked immediately on reset.
e.reset_idx(ids);assert torch.all(e._critic_foot_features()[ids]==0.)
e._foot_centers=original_centers
e.reset()
policy=torch.jit.load(os.environ.get('TEN_F_CHECK_POLICY', '/home/z/10f-command-modes-20261021-01/validation/checkpoints/10000/policy_10000.pt')).to(e.device).eval()
max_torque=0.;resets=0
effective_park_steps=0
original_reward=e.compute_reward
def check_effective_command():
 global effective_park_steps
 parked=e.command_mode==1
 assert torch.all(e.commands[parked,:3]==0.)
 assert torch.all(e.commands[parked,4]==cfg.commands.standing_height)
 assert torch.all(e._stationary_command_mask()[parked])
 effective_park_steps+=int(parked.sum())
 original_reward()
e.compute_reward=check_effective_command
for _ in range(256):
 with torch.no_grad(): result=e.step(policy(e.obs_buf))
 obs,priv,reward,done=result[:4]
 assert obs.shape==(32,276) and priv.shape==(32,267)
 assert result[-1].shape[1]==267
 for t in (obs,priv,reward,e.root_states,e.sole_velocities):assert torch.isfinite(t).all()
 max_torque=max(max_torque,e.torques.abs().max().item());assert max_torque<=120.0001
 resets+=done.sum().item()
assert effective_park_steps>0
assert torch.equal(e.obs_buf[:,:3],e.commands[:,:3]*e.commands_scale)
runner,_=task_registry.make_alg_runner(e,'10f',args=args,log_root=None)
assert runner.alg.actor_critic.critic[0].in_features==267
with torch.no_grad():
 assert runner.alg.actor_critic.evaluate(e.privileged_obs_buf).shape==(32,1)
loss=runner.alg.actor_critic.estimator.update(e.obs_buf,e.privileged_obs_buf)
assert all(torch.isfinite(torch.tensor(x)) for x in loss)
report={'passed':True,'actor_shape':[32,276],'critic_shape':[32,267],'terminal_shape_checked':True,'velocity_target_slice':[46,49],'estimator_update_finite':True,'zero_command_reward_values_identical':True,'hip_symmetry_disabled_for_commanded_motion':True,'pure_yaw_does_not_trigger_stand_still':True,'command_deadband_cases_checked':len(command_cases),'new_rewards_zero_at_zero_command':True,'wall_with_positive_vertical_force_is_not_support':True,'high_clearance_penalty_increases':True,'one_bonus_per_landing':True,'reset_foot_features_cleared':True,'physics_steps':256,'reset_count':resets,'max_torque_nm':max_torque,'only_diagnostic_estimator_update':True}
report.update(command_sample_count=int(histogram.sum()),command_mode_fractions=fractions.cpu().tolist(),
              sampling_all_terrain_types_checked=True,move_to_park_transitions=move_to_park,
              heading_cannot_override_parking=True,manual_evaluation_commands_preserved=True,
              exact_parking_environment_steps=effective_park_steps)
report.update(hip_report)
report.update(impact_report)
out=ROOT.parent/'validation';out.mkdir(exist_ok=True);(out/'framework_check.json').write_text(json.dumps(report,indent=2)+'\n')
print('CHECK_CONTACT_CRITIC_PASSED '+json.dumps(report),flush=True)
