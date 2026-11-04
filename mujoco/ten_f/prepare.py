"""Build the faithful 10f MJCF and export the HIM inference network."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import mujoco
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CHECKPOINT = ROOT / 'logs/10f_stairs/Oct10_17-09-37_stairs_v1/model_5000.pt'
JOINTS = ['FL_hip_joint', 'FL_thigh_joint', 'FL_calf_joint',
          'FR_hip_joint', 'FR_thigh_joint', 'FR_calf_joint',
          'RL_hip_joint', 'RL_htigh_joint', 'RL_calf_joint',
          'RR_hip_joint', 'RR_thigh_joint', 'RR_calf_joint']
DEFAULT = [-0.05, -0.8, 1.5, 0.05, 0.8, -1.5,
           0.05, -0.8, 1.5, -0.05, 0.8, -1.5]


class InferencePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(276, 128), nn.ELU(),
                                     nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 19))
        self.actor = nn.Sequential(nn.Linear(65, 512), nn.ELU(),
                                   nn.Linear(512, 256), nn.ELU(),
                                   nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 12))

    def forward(self, history):
        estimate = self.encoder(history)
        return self.actor(torch.cat((history[:, :46], estimate[:, :3],
                                     F.normalize(estimate[:, 3:], p=2.0, dim=-1)), dim=-1))


def main():
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location('converter', ROOT / 'mujoco/scripts/urdf_to_xml.py')
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
    parsed = converter.parse_urdf(ROOT / 'resources/robots/10f/urdf/10f_collision.urdf')
    robot = converter.build_mjcf(*parsed, {'spawn_height': 0.42, 'effort_mult': 1.0})
    robot.find('compiler').set('meshdir', '../../resources/robots/10f/meshes')
    robot.find('option').set('gravity', '0 0 -9.81')
    robot.find('option').set('integrator', 'implicitfast')
    joint_default = robot.find('default/joint')
    joint_default.attrib.update(damping='0', armature='0', frictionloss='0')
    robot.find('default/geom').attrib.update(friction='1 0.005 0.0001', condim='3')
    # Preserve off-diagonal inertia, which the shared converter omits.
    links = parsed[2]
    for body in robot.findall('.//body'):
        source = links[body.get('name')].find('inertial')
        target = body.find('inertial')
        if source is not None:
            _, rpy = converter.parse_origin(source.find('origin'))
            if any(abs(v) > 1e-9 for v in rpy):
                raise ValueError('Nonzero inertia rotation needs explicit tensor rotation')
            inertia = source.find('inertia')
            target.attrib.pop('diaginertia', None)
            target.set('fullinertia', ' '.join(inertia.get(k, '0') for k in
                                             ('ixx', 'iyy', 'izz', 'ixy', 'ixz', 'iyz')))
        for index, geom in enumerate(body.findall('geom')):
            geom.set('name', body.get('name') + '_geom_' + str(index))
            if geom.get('contype') != '0':
                # Training disabled self-collisions; retain terrain contacts.
                geom.attrib.update(contype='2', conaffinity='1')
    floor = robot.find('worldbody/geom')
    floor.attrib.update(contype='1', conaffinity='2', rgba='0.55 0.58 0.62 1', size='20 20 0.1')
    robot.find('visual').append(ET.Element('global', offwidth='960', offheight='540'))
    (HERE / '10f.xml').write_text(converter.prettify(robot))
    model = mujoco.MjModel.from_xml_path(str(HERE / '10f.xml'))
    if model.nu != 12 or model.nq != 19 or model.nv != 18:
        raise ValueError('Unexpected 10f dimensions')
    config = {'joint_names': JOINTS, 'default_angles': DEFAULT, 'kp': 80., 'kd': 2.,
              'action_scale': 0.35, 'sim_dt': 0.005, 'decimation': 4,
              'height_range': [0.37, 0.41], 'height_command': 0.39,
              'heading_command': True, 'heading_target': 0.0,
              'obs_scales': {'lin_vel': 2., 'ang_vel': 0.25, 'dof_pos': 1., 'dof_vel': 0.05},
              'clip_observations': 100., 'clip_actions': 100.,
              'checkpoint_source': str(CHECKPOINT)}
    (HERE / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    policies = HERE / 'policies'
    policies.mkdir(exist_ok=True)
    shutil.copy2(CHECKPOINT, policies / 'checkpoint_5000.pt')
    state = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)['model_state_dict']
    policy = InferencePolicy().eval()
    policy.load_state_dict({('encoder.' + k[len('estimator.encoder.'):] if k.startswith('estimator.encoder.') else k): v
                            for k, v in state.items() if k.startswith(('actor.', 'estimator.encoder.'))})
    # Compare the exported network against the repository's original inference.
    sys.path.insert(0, str(ROOT.parent / 'rsl_rl'))
    from rsl_rl.modules.him_actor_critic import HIMActorCritic
    original = HIMActorCritic(276, 239, 46, 12).eval()
    original.load_state_dict(state)
    torch.manual_seed(1)
    samples = torch.randn(256, 276)
    with torch.inference_mode():
        error = float((policy(samples) - original.act_inference(samples)).abs().max())
    if error > 1e-6:
        raise ValueError('Policy export differs from original: {}'.format(error))
    torch.jit.script(policy).save(str(policies / 'policy_5000.pt'))
    print(json.dumps({'nq': model.nq, 'nv': model.nv, 'nu': model.nu,
                      'total_mass_kg': float(model.body_mass.sum()),
                      'export_max_error': error}, indent=2))


if __name__ == '__main__':
    main()
