"""Server-side nominal URDF/MJCF contract; not a proof of solver equivalence."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET


def check_contract(root, cfg):
    urdf = ET.parse(root/'resources/robots/10f/urdf/10f_collision.urdf').getroot()
    mjcf = ET.parse(root/'mujoco/ten_f/10f.xml').getroot()
    control = json.loads((root/'mujoco/ten_f/config.json').read_text())
    joints = {j.get('name'): j for j in urdf.findall('joint') if j.get('type') == 'revolute'}
    mj_joints = {j.get('name'): j for j in mjcf.findall('.//joint') if j.get('name')}
    motors = {a.get('joint'): a for a in mjcf.findall('actuator/motor')}
    assert len(joints) == len(motors) == 12
    for name, j in joints.items():
        limit = j.find('limit')
        expected = [float(limit.get('lower')), float(limit.get('upper'))]
        actual = list(map(float, mj_joints[name].get('range').split()))
        assert max(abs(a-b) for a,b in zip(expected,actual)) < 1.e-7, name
        assert float(limit.get('effort')) == 120.
        assert list(map(float,motors[name].get('ctrlrange').split())) == [-120.,120.]
        assert control['default_angles'][control['joint_names'].index(name)] == cfg.init_state.default_joint_angles[name]
    shapes = []
    for link in urdf.findall('link'):
        body = mjcf.find(".//body[@name='%s']" % link.get('name'))
        assert body is not None, link.get('name')
        collision_geoms = [g for g in body.findall('geom') if g.get('contype') != '0']
        collisions = link.findall('collision')
        assert len(collision_geoms) == len(collisions), link.get('name')
        for source, target in zip(collisions, collision_geoms):
            geometry = list(source.find('geometry'))[0]
            kind = geometry.tag
            assert kind == target.get('type'), link.get('name')
            sizes = list(map(float,target.get('size').split()))
            if kind == 'box': expected = [float(v)/2 for v in geometry.get('size').split()]
            elif kind == 'sphere': expected = [float(geometry.get('radius'))]
            elif kind == 'cylinder': expected = [float(geometry.get('radius')),float(geometry.get('length'))/2]
            else: raise AssertionError('Unexpected collision geometry: '+kind)
            assert max(abs(a-b) for a,b in zip(expected,sizes)) < 1.e-7
            xyz = source.find('origin')
            expected_pos = [float(v) for v in (xyz.get('xyz','0 0 0') if xyz is not None else '0 0 0').split()]
            actual_pos = [float(v) for v in target.get('pos','0 0 0').split()]
            assert max(abs(a-b) for a,b in zip(expected_pos,actual_pos)) < 1.e-7
            assert target.get('contype') == '2' and target.get('conaffinity') == '1'
            shapes.append({'body':link.get('name'),'kind':kind,'dimensions':sizes})
    source_mass = sum(float(m.get('value')) for m in urdf.findall('link/inertial/mass'))
    target_mass = sum(float(m.get('mass')) for m in mjcf.findall('.//inertial'))
    assert abs(source_mass-target_mass) < 1.e-6
    assert cfg.asset.replace_cylinder_with_capsule is False
    assert cfg.asset.self_collisions == 1
    assert cfg.control.stiffness['joint'] == control['kp'] == 80.
    assert cfg.control.damping['joint'] == control['kd'] == 2.
    assert cfg.control.action_scale == control['action_scale'] == .25
    assert cfg.control.decimation == control['decimation'] == 4
    assert cfg.sim.dt == control['sim_dt'] == float(mjcf.find('option').get('timestep')) == .005
    return dict(passed=True, joint_count=12, joint_ranges_equal=True, torque_cap_nm=120.,
        nominal_mass_kg=source_mass, collision_shapes=shapes,
        cylinder_replacement_disabled=True, pd_equal=True, physics_dt=.005, policy_dt=.02,
        limitations=['Shape poses checked for translation; no dynamic contact equivalence is claimed.',
                    'PhysX and MuJoCo contact and limit solvers remain different.',
                    'Training randomized 0-15ms delay is an envelope; nominal MuJoCo uses zero delay.'])


def check_stair_profile(env):
    import numpy as np
    terrain = env.terrain
    origin = terrain.env_origins[7,4]  # The existing 20cm ascending pyramid.
    x = np.array([1.45+.30*k for k in range(9)])
    px = np.floor((origin[0]+x+env.cfg.terrain.border_size)/env.cfg.terrain.horizontal_scale).astype(int)
    py = int(np.floor((origin[1]+env.cfg.terrain.border_size)/env.cfg.terrain.horizontal_scale))
    profile = terrain.height_field_raw[px,py]*env.cfg.terrain.vertical_scale-origin[2]
    np.testing.assert_allclose(profile, .20*np.arange(1,10), atol=1.e-5)
    return dict(centerline_tread_height_matches_mujoco=True, sample_x_m=x.tolist(),
                native_relative_heights_m=profile.tolist(),
                limitation='Tread-center heights match; triangle edge contacts and sideways routes need physical evaluation.')
