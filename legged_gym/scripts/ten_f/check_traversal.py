"""Server-only behavioral checks of traversal credit and completion."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'rsl_rl'))
import isaacgym
import torch
from legged_gym.envs.ten_f.ten_f_robot import TenFRobot
for direction in ([1.,0.],[-1.,0.],[0.,1.],[0.,-1.]):
 for stair_sign in (1.,-1.):
  d=torch.tensor([direction]);e=NS(cfg=NS(terrain=NS(terrain_length=8.)),dt=.02)
  e.commands=torch.zeros(1,5);e.commands[:,:2]=d*.6
  e.base_quat=torch.tensor([[0.,0.,0.,1.]])
  e.root_states=torch.zeros(1,13);e.root_states[:,:2]=d*3.8;e.root_states[:,7:9]=d*.5
  e.env_origins=torch.zeros(1,3);e.base_ang_vel=torch.zeros(1,3)
  e.projected_gravity=torch.tensor([[0.,0.,-1.]])
  e.reset_buf=torch.zeros(1,dtype=torch.bool);e.stair_mask=torch.ones(1,dtype=torch.bool)
  e.stair_direction=torch.tensor([stair_sign]);e.traversal_progress=torch.zeros(1)
  e.traversal_complete=torch.zeros(1);e.traversal_paid=torch.zeros(1,dtype=torch.bool);e.traversal_stable_time=torch.zeros(1)
  feet=torch.zeros(1,4,3);feet[:,:,:2]=d[:,None,:]*3.6
  ground=torch.full((1,4),.6*stair_sign)
  e._foot_centers=lambda:feet;e._ground_height=lambda f:ground
  def step(novel=.01):
   TenFRobot._update_traversal_state(e,e.root_states[:,:2].abs(),torch.tensor([3.8]),torch.tensor([novel]),torch.tensor([.6]),torch.tensor([.39]),torch.tensor([True]),torch.tensor([True]))
  step();assert e.traversal_progress.item()>0
  step(0.);assert e.traversal_progress.item()==0
  ground[:,2:]=0 # Front-only ascent/descent must not count as completion.
  for _ in range(10):step()
  assert not e.traversal_paid.item()
  ground[:]=.6*stair_sign
  paid=0
  for _ in range(20):step();paid+=e.traversal_complete.item()
  assert paid==1
  e.commands[:]=0;step();assert e.traversal_progress.item()==e.traversal_complete.item()==0
  e.commands[:,:2]=d*.6;e.root_states[:,7:9]=-d*.5;step();assert e.traversal_progress.item()==0
print('TRAVERSAL_CHECK_PASSED: four directions, ascent/descent, novel progress, front-only rejection, one completion, zero command, opposing motion')
