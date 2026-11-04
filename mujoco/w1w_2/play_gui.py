#!/usr/bin/env python3
"""W1W_2 MuJoCo GUI, policy interface and terrain generation."""
from __future__ import annotations

import argparse
from copy import deepcopy
from contextlib import nullcontext
from dataclasses import dataclass
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mujoco-gui" / "src"))
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import mujoco
import onnxruntime as ort
from runtime_control import (MapSpec, MotorCommandDelay, RuntimeControl,
                             bundled_map_spec, compose_scene, make_runtime_config)
from runtime_control.pd_gains import make_pd_gain_profile, resolve_pd_gains, resolve_velocity_gains

# Policy and training contract
HERE = Path(__file__).resolve().parent
ASSET_DIR = HERE.parents[1] / "resources/robots/w1w_urdf1"
W1W_VISUAL_XML = HERE.parent / "w1w" / "w1w.xml"
CONFIG = json.loads((HERE.parents[1] / "logs/w1w_2_rough/terrain_good/config_snapshot/env_cfg.json").read_text())
JOINTS = tuple(
    "ft_foot_joint" if (leg, part) == ("fr", "foot") else f"{leg}_{part}_joint"
    for leg in ("fl", "fr", "rl", "rr")
    for part in ("hip", "thigh", "calf", "foot")
)
OBSERVATION_LAYOUT = "command(3),base_ang_vel(3),projected_gravity(3),joint_pos_with_zero_wheels(16),joint_vel(16),previous_action(16),height_command(1)"


def contract(config):
    """Only quantities consumed during deployment, excluding training DR."""
    return {
        "joint_names": JOINTS,
        "frame_size": config["env"]["num_one_step_observations"],
        "history_size": config["env"]["num_observations"],
        "history_order": "newest_first,whole_frames",
        "observation_layout": OBSERVATION_LAYOUT,
        "control": config["control"],
        "normalization": config["normalization"],
        "default_joint_angles": config["init_state"]["default_joint_angles"],
        "physics_dt": config["sim"]["dt"],
        "height_range": config["commands"]["ranges"]["range_height"],
        "default_height": config["rewards"]["base_height_target"],
    }


def contract_hash(config):
    value = json.dumps(contract(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(value.encode()).hexdigest()


# Robot observations, control and URDF conversion
WHEELS = np.array([3, 7, 11, 15])
LEGS = np.array([i for i in range(16) if i not in WHEELS])
DEFAULT_Q = np.array([CONFIG["init_state"]["default_joint_angles"][n] for n in JOINTS])
DIRECTIONS = np.array([CONFIG["control"]["wheel_directions"][JOINTS[i]] for i in WHEELS])
PHYSICS_DT = CONFIG["sim"]["dt"]
DECIMATION = CONFIG["control"]["decimation"]
POLICY_DT = PHYSICS_DT * DECIMATION
FRAME_SIZE, HISTORY = 58, 6
SPAWN_HEIGHT = CONFIG["init_state"]["pos"][2]
HEIGHT_RANGE = CONFIG["commands"]["ranges"]["range_height"]
DEFAULT_HEIGHT = CONFIG["rewards"]["base_height_target"]


def inverse_rotate(quat, vector):
    """MuJoCo wxyz quaternion, world vector -> body coordinates."""
    w, xyz = float(quat[0]), np.asarray(quat[1:4])
    vector = np.asarray(vector)
    return vector * (2*w*w-1) - 2*w*np.cross(xyz, vector) + 2*xyz*np.dot(xyz, vector)


class ActorObservation:
    """Whole-frame history, newest first; cleared to zeros at reset."""
    def __init__(self):
        self.history = np.zeros((HISTORY, FRAME_SIZE), dtype=np.float32)

    def reset(self):
        self.history.fill(0)

    def build(self, command, ang, quat, position, velocity, action):
        command = np.asarray(command, dtype=np.float32)
        if command.shape != (4,) or not np.all(np.isfinite(command)):
            raise ValueError("Command must be finite [vx, vy, yaw_rate, height]")
        pos = np.asarray(position) - DEFAULT_Q
        pos[WHEELS] = 0  # Unbounded wheel angles never enter the actor.
        scales = CONFIG["normalization"]["obs_scales"]
        lo, hi = HEIGHT_RANGE
        frame = np.concatenate((
            command[:3] * [scales["lin_vel"], scales["lin_vel"], scales["ang_vel"]],
            np.asarray(ang) * scales["ang_vel"], inverse_rotate(quat, [0, 0, -1]),
            pos * scales["dof_pos"], np.asarray(velocity) * scales["dof_vel"],
            action, [(command[3] - (lo+hi)/2) / ((hi-lo)/2)],
        )).astype(np.float32)
        if frame.shape != (FRAME_SIZE,) or not np.all(np.isfinite(frame)):
            raise FloatingPointError("Invalid W1W observation frame")
        self.history[1:] = self.history[:-1].copy()
        self.history[0] = frame
        limit = CONFIG["normalization"]["clip_observations"]
        np.clip(self.history, -limit, limit, out=self.history)
        return self.history.reshape(1, -1).copy()


def control_torques(action, position, velocity, effort, kp=80., kd=2., strength=1., limit_scale=1., wheel_velocity_kp=None):
    """Explicit 200 Hz PD + wheel speed control, matching training clipping."""
    cfg = CONFIG["control"]
    action = np.clip(action, -CONFIG["normalization"]["clip_actions"],
                     CONFIG["normalization"]["clip_actions"])
    target = DEFAULT_Q[LEGS] + cfg["action_scale"] * action[LEGS]
    hip = np.array(["hip" in JOINTS[i] for i in LEGS])
    target[hip] = DEFAULT_Q[LEGS][hip] + cfg["action_scale"] * cfg["hip_reduction"] * action[LEGS][hip]
    torque = np.zeros(16)
    torque[LEGS] = kp * (target - position[LEGS]) - kd * velocity[LEGS]
    wheel_kp = cfg["wheel_velocity_kp"] if wheel_velocity_kp is None else wheel_velocity_kp
    torque[WHEELS] = wheel_kp * (
        cfg["wheel_action_scale"] * DIRECTIONS * action[WHEELS] - velocity[WHEELS])
    return np.clip(torque * strength, -effort * limit_scale, effort * limit_scale)


def prepare_robot(path):
    """Import exact training inertias, joints and primitive collision shapes."""
    source = ASSET_DIR / "urdf/w1w_urdf1.urdf"
    root = ET.parse(source).getroot()
    assets = {}
    if hasattr(mujoco.MjSpec, "find_body"):
        # The older URDF importer warns when multiple geoms have empty names.
        for link in root.findall("link"):
            for kind in ("visual", "collision"):
                for index, geom in enumerate(link.findall(kind)):
                    if not geom.get("name"):
                        geom.set("name", "%s_%s_%d" % (link.get("name"), kind, index))
    for mesh in root.iter("mesh"):
        mesh_path = (source.parent / mesh.get("filename")).resolve()
        if hasattr(mujoco.MjSpec, "find_body"):
            assets[mesh_path.name] = mesh_path.read_bytes()
            mesh.set("filename", mesh_path.name)
        else:
            mesh.set("filename", str(mesh_path))
    ET.SubElement(ET.SubElement(root, "mujoco"), "compiler",
                  discardvisual="false", fusestatic="false")
    urdf = ET.tostring(root, encoding="unicode")
    if hasattr(mujoco.MjSpec, "find_body"):
        # MuJoCo 3.2 (used by the Python 3.8 gym environment) exposes an
        # instance parser and find_body; newer versions expose class parsing.
        spec = mujoco.MjSpec()
        spec.from_string(urdf, assets)
        spec.meshdir = str((ASSET_DIR / "meshes").resolve())
        base = spec.find_body("base")
        base.add_freejoint().name = "root"
    else:
        spec = mujoco.MjSpec.from_string(urdf)
        base = spec.body("base")
        base.add_freejoint(name="root")
    spec.compile()  # Populate derived inertias before serializing.
    mjcf = ET.fromstring(spec.to_xml())
    if hasattr(mujoco.MjSpec, "find_body"):
        # Ensure scene composition can locate meshes after writing the XML to
        # a temporary directory, regardless of MuJoCo's meshdir serialization.
        compiler = mjcf.find("compiler")
        if compiler is not None:
            compiler.attrib.pop("meshdir", None)
        for mesh in mjcf.findall("./asset/mesh"):
            name = mesh.get("file")
            if name and not Path(name).is_absolute():
                mesh.set("file", str((ASSET_DIR / "meshes" / name).resolve()))
    ET.SubElement(mjcf, "option", timestep=str(PHYSICS_DT),
                  integrator="implicitfast", iterations="50", gravity="0 0 -9.81")
    # Isaac Gym self_collisions=1 disables all robot self collisions.
    robot_geoms = list(mjcf.find("worldbody").iter("geom"))
    for i, geom in enumerate(robot_geoms):
        if geom.get("contype", "1") == "0" and geom.get("conaffinity", "1") == "0":
            continue
        # Groups 3–5 are hidden by MuJoCo's default viewer options. Keep the
        # physical shapes available for inspection without overlaying visuals.
        geom.attrib.update(name=f"w1w_collision_{i}", group="3", contype="2", conaffinity="1",
                           condim="3", friction="1.0 0.005 0.0001")
    # Match the original W1W viewer's sky and overhead, shadow-free light.
    # Keep the URDF-derived robot, physical contacts and controller unchanged.
    visual_source = ET.parse(W1W_VISUAL_XML).getroot()
    skybox = visual_source.find('./asset/texture[@type="skybox"]')
    if skybox is not None:
        mjcf.find("asset").append(deepcopy(skybox))
    visual = visual_source.find("visual")
    if visual is not None and mjcf.find("visual") is None:
        mjcf.insert(0, deepcopy(visual))
    light = deepcopy(visual_source.find("./worldbody/light"))
    light.set("castshadow", "false")  # W1W sets this in its light defaults.
    mjcf.find("worldbody").append(light)
    actuator = ET.SubElement(mjcf, "actuator")
    joint_by_name = {j.get("name"): j for j in root.findall("joint")}
    effort = np.array([float(joint_by_name[n].find("limit").get("effort")) for n in JOINTS])
    for name, limit in zip(JOINTS, effort):
        ET.SubElement(actuator, "motor", name=name+"_motor", joint=name, gear="1",
                      ctrllimited="true", ctrlrange=f"{-limit} {limit}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(ET, "indent"):
        ET.indent(mjcf)
    ET.ElementTree(mjcf).write(path, encoding="utf-8", xml_declaration=True)
    return effort


# Optional combined terrain
SECTIONS = (
    (3, 9, "20 cm stairs, 30 cm treads"),
    (11, 18, "25 degree ascent and descent"),
    (20, 26, "15 degree cross slope"),
    (28, 35, "rough ground, 10 cm peak-to-trough"),
    (37, 43, "waves, 20 cm peak-to-trough"),
    (45, 52, "staggered stepping stones"),
    (54, 59, "15/20 cm obstacles"),
    (60, 60.4, "40 cm gap"),
)


def all_terrain_map(path: Path) -> MapSpec:
    """Build one continuous map containing multiple hard terrain sections."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.linspace(-3, 65, 1361)
    y = np.linspace(-4, 4, 161)
    xx, yy = np.meshgrid(x, y)
    height = np.zeros_like(xx)

    # Eight 20 cm steps up, a landing, then eight steps down.
    up = (xx >= 3) & (xx < 5.4)
    height[up] = .2 * np.minimum(8, 1 + np.floor((xx[up] - 3 + 1e-8) / .3))
    height[(xx >= 5.4) & (xx < 6.6)] = 1.6
    down = (xx >= 6.6) & (xx < 9)
    height[down] = .2 * np.maximum(0, 7 - np.floor((xx[down] - 6.6 + 1e-8) / .3))

    slope = math.tan(math.radians(25))
    mask = (xx >= 11) & (xx < 14)
    height[mask] = (xx[mask] - 11) * slope
    height[(xx >= 14) & (xx < 15)] = 3 * slope
    mask = (xx >= 15) & (xx < 18)
    height[mask] = (18 - xx[mask]) * slope

    # Smooth entrance/exit to the transverse slope; centre line stays at z=0.
    mask = (xx >= 20) & (xx < 26)
    blend = np.clip(np.minimum(xx - 20, 26 - xx), 0, 1)
    height[mask] = (yy * math.tan(math.radians(15)) * blend)[mask]

    # Independent 10 cm-spaced random height samples, interpolated to 5 cm.
    rng = np.random.default_rng(20261014)
    coarse = rng.uniform(-.05, .05, (81, 71))
    from scipy.interpolate import RegularGridInterpolator
    interp = RegularGridInterpolator((np.linspace(-4,4,81), np.linspace(28,35,71)), coarse)
    mask = (xx >= 28) & (xx <= 35)
    fade = np.clip(np.minimum(xx[mask]-28, 35-xx[mask]) / .5, 0, 1)
    height[mask] = interp(np.column_stack((yy[mask], xx[mask]))) * fade

    mask = (xx >= 37) & (xx <= 43)
    phase = 2 * np.pi * 4 * (xx[mask] - 37) / 6
    fade = np.clip(np.minimum(xx[mask]-37, 43-xx[mask]) / .5, 0, 1)
    height[mask] = .1 * np.sin(phase) * fade
    height[(xx >= 45) & (xx <= 52)] = -.15
    height[(xx >= 60) & (xx < 60.4)] = -.25

    z_min, z_max = float(height.min()), float(height.max())
    elevation = (height-z_min)/(z_max-z_min)
    root = ET.Element("mujoco", model="w1w_all_terrain")
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "hfield", name="challenge_surface", nrow=str(len(y)), ncol=str(len(x)),
                  size=f"34 4 {z_max-z_min:.9f} .1",
                  elevation=" ".join(f"{v:.6f}" for v in elevation.ravel()))
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "geom", name="challenge_ground", type="hfield", hfield="challenge_surface",
                  pos=f"31 0 {z_min:.9f}", rgba=".3 .4 .45 1", friction=".8 .02 .001", condim="3")

    def box(name, pos, size, color):
        ET.SubElement(world, "geom", name=name, type="box", pos=" ".join(map(str,pos)),
                      size=" ".join(map(str,size)), rgba=color, friction=".8 .02 .001", condim="3")

    for i in range(10):
        # Top surfaces at ground reference z=0.12, with 15 cm longitudinal gaps.
        box(f"stone_{i}", (45.45+i*.65, (-1 if i%2 else 1)*.2, -.015),
            (.25,.5,.135), ".55 .6 .65 1")
    for i, h in enumerate((.15,.2,.15,.2)):
        box(f"obstacle_{i}", (54.5+i*1.2,0,h/2), (.06,1.3,h/2), ".7 .45 .2 1")
    # Visual start-of-section markers outside the central driving corridor.
    for i,(start,_,_) in enumerate(SECTIONS):
        box(f"marker_{i}", (start,-3.8,.15), (.08,.08,.15), ".9 .65 .15 1")
    if hasattr(ET, "indent"):
        ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return MapSpec(path, contact_params={"condim":"3"})


# GUI and simulation
PD_PROFILE = make_pd_gain_profile([name for i, name in enumerate(JOINTS) if i % 4 != 3], 80., 2., 80., 2.)
PD_PROFILE["velocity_gains"] = [dict(label=JOINTS[i], kp=float(CONFIG["control"]["wheel_velocity_kp"])) for i in (3, 7, 11, 15)]

ROOT = Path(__file__).resolve().parents[2]
MAPS = ("stairs", "cross_stairs", "cross_slope", "perlin_rough", "all_terrain",
        "rc26_track", "race_track", "google_barkour", "gap_jump", "hurdles",
        "suspended_steps", "dynamic_obstacles")
SPAWNS = {name: (0., 0., SPAWN_HEIGHT, 0.) for name in ("flat", *MAPS)}
SPAWNS["rc26_track"] = (3.7, -9., SPAWN_HEIGHT, math.pi/2)
SPAWNS["google_barkour"] = (1., -1.5, SPAWN_HEIGHT, 0.)

def flat_map(path):
  root = ET.Element("mujoco", {"model": "flat"})
  asset = ET.SubElement(root, "asset")
  visual_source = ET.parse(W1W_VISUAL_XML).getroot()
  asset.append(deepcopy(visual_source.find('./asset/texture[@name="plane"]')))
  asset.append(deepcopy(visual_source.find('./asset/material[@name="plane"]')))
  world = ET.SubElement(root, "worldbody")
  ET.SubElement(world, "geom", {
    "name": "ground", "type": "plane", "size": "30 30 .1",
    "material": "plane", "rgba": "0.5 0.9 0.9 0.1",
    "friction": ".8 .02 .001", "condim": "3",
  })
  ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
  return MapSpec(path)


def build_scene(args):
  out = args.output_dir.expanduser().resolve() / ("all_maps" if args.gui else args.map)
  out.mkdir(parents=True, exist_ok=True)
  robot = out / f"{args.robot}_native.xml"
  prepare_robot(robot)
  if args.gui:
    specs = {"flat": flat_map(out / "flat.xml")}
    specs["all_terrain"] = all_terrain_map(out / "all_terrain.xml")
    specs.update({
      name: bundled_map_spec(
        name, minimum_box_half_thickness=0.025,
        contact_params={"condim": "3"},
      ) for name in MAPS if name != "all_terrain"
    })
    if args.terrain_xml:
      specs["custom"] = MapSpec(args.terrain_xml.expanduser().resolve())
  else:
    if args.terrain_xml:
      name, spec = "custom", MapSpec(args.terrain_xml.expanduser().resolve())
    elif args.map == "all_terrain":
        name, spec = "all_terrain", all_terrain_map(out / "all_terrain.xml")
    elif args.map == "flat":
      name, spec = "flat", flat_map(out / "flat.xml")
    else:
      name = args.map
      spec = bundled_map_spec(
        name, minimum_box_half_thickness=0.025,
        contact_params={"condim": "3"},
      )
    specs = {name: spec}
  scene = compose_scene(
    robot, specs, out / "scene.xml", robot_body_name="base",
    minimum_box_half_thickness=0.025,
  )
  return scene, specs, "custom" if args.terrain_xml else args.map


@dataclass
class Commands:
  value: np.ndarray
  reset: bool = False
  push: bool = False
  paused: bool = False

  def on_key(self, code):
    try:
      key = chr(code).upper()
    except (ValueError, OverflowError):
      return
    if key == "W":
      self.value[0] = min(1.5, self.value[0] + 0.1)
    elif key == "S":
      self.value[0] = max(-0.8, self.value[0] - 0.1)
    elif key in {"A", "Q"}:
      if key == "A":
        self.value[1] = min(1.0, self.value[1] + 0.1)
      else:
        self.value[2] = min(1.0, self.value[2] + 0.1)
    elif key in {"D", "E"}:
      if key == "D":
        self.value[1] = max(-1.0, self.value[1] - 0.1)
      else:
        self.value[2] = max(-1.0, self.value[2] - 0.1)
    elif key == "X":
      self.value[:3] = 0.0
      self.value[3] = DEFAULT_HEIGHT
    elif key in {"Z", "C"}:
      self.value[3] = np.clip(self.value[3] + (0.01 if key == "C" else -0.01), *HEIGHT_RANGE)
    elif key == "R":
      self.reset = True
    elif key == "P":
      self.push = True
    elif key == " ":
      self.paused = not self.paused
    print(f"[command] vx={self.value[0]:+.2f}, vy={self.value[1]:+.2f}, yaw={self.value[2]:+.2f}")



class Player:
  def __init__(self, model, policy, spawn):
    self.model, self.data, self.spawn = model, mujoco.MjData(model), spawn
    # Maps may have movable obstacles: resolve robot addresses by name.
    ids = [model.joint(n).id for n in JOINTS]
    self.qpos_ids = np.array([model.jnt_qposadr[i] for i in ids])
    self.dof_ids = np.array([model.jnt_dofadr[i] for i in ids])
    self.act_ids = np.array([model.actuator(n+"_motor").id for n in JOINTS])
    self.effort = model.actuator_ctrlrange[self.act_ids, 1].copy()
    self.base_id = model.body("base").id
    root_id = model.joint("root").id
    self.root_qpos = int(model.jnt_qposadr[root_id])
    self.root_dof = int(model.jnt_dofadr[root_id])
    self.obs = ActorObservation()
    self.last_action = np.zeros(16, dtype=np.float32)
    self.motor_delay = MotorCommandDelay(PHYSICS_DT)
    self.session = None
    if policy is not None:
      options = ort.SessionOptions()
      options.intra_op_num_threads = options.inter_op_num_threads = 1
      self.session = ort.InferenceSession(str(policy.resolve()), sess_options=options,
                                          providers=["CPUExecutionProvider"])
      inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
      if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("Expected a single estimator+actor ONNX input and output")
      inp, out = inputs[0], outputs[0]
      if len(inp.shape) != 2 or inp.shape[-1] != 348 or out.shape[-1] != 16:
        raise ValueError(f"Expected W1W ONNX [batch,348]->[batch,16], got {inp.shape}->{out.shape}")
      signature = self.session.get_modelmeta().custom_metadata_map.get("w1w_contract_sha256")
      if signature and signature != contract_hash(CONFIG):
        raise ValueError("ONNX control/observation profile does not match this W1W player")
      self.input_name, self.output_name = inp.name, out.name
    self.reset()

  def reset(self):
    mujoco.mj_resetData(self.model, self.data)
    x, y, z, yaw = self.spawn
    i = self.root_qpos
    self.data.qpos[i:i+7] = [x, y, z, math.cos(yaw/2), 0, 0, math.sin(yaw/2)]
    self.data.qpos[self.qpos_ids] = DEFAULT_Q
    self.last_action.fill(0)
    self.obs.reset()
    self.motor_delay.reset()
    self.steps = 0
    mujoco.mj_forward(self.model, self.data)

  def push(self):
    self.data.xfrc_applied[self.base_id, :3] = (80., 0., 20.)

  def step(self, command, runtime=None, state=None):
    velocity = np.zeros(6)
    # BODY uses principal-inertia axes, which are rotated in this URDF.
    # Training observes the link frame; XBODY selects that frame explicitly.
    mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY,
                             self.base_id, velocity, 1)
    obs = self.obs.build(command, velocity[:3], self.data.xquat[self.base_id],
                         self.data.qpos[self.qpos_ids], self.data.qvel[self.dof_ids],
                         self.last_action)
    action = np.zeros(16, dtype=np.float32) if self.session is None else np.asarray(
        self.session.run([self.output_name], {self.input_name: obs})[0], dtype=np.float32).reshape(-1)
    if action.shape != (16,) or not np.isfinite(action).all():
      raise FloatingPointError("Invalid W1W policy action")
    clip = CONFIG["normalization"]["clip_actions"]
    self.last_action[:] = np.clip(action, -clip, clip)
    state = state or {}
    ratio = float(state.get("torque_limit", max(self.effort))) / max(self.effort)
    # UI scales all hard effort limits proportionally, including wheels.
    self.model.actuator_ctrlrange[self.act_ids, 0] = -self.effort * ratio
    self.model.actuator_ctrlrange[self.act_ids, 1] = self.effort * ratio
    kp, kd = resolve_pd_gains(PD_PROFILE, state)
    wheel_kp = resolve_velocity_gains(PD_PROFILE, state)
    for _ in range(DECIMATION):
      delayed = self.motor_delay.apply(self.last_action, float(state.get("motor_delay_ms", 0.)))
      self.data.ctrl[self.act_ids] = control_torques(
          delayed, self.data.qpos[self.qpos_ids], self.data.qvel[self.dof_ids], self.effort,
          kp=np.asarray(kp), kd=np.asarray(kd), wheel_velocity_kp=np.asarray(wheel_kp),
          strength=float(state.get("motor_strength", 1.)), limit_scale=ratio)
      if runtime is not None:
        runtime.apply_external_forces(self.model, self.data)
      mujoco.mj_step(self.model, self.data)
    self.data.xfrc_applied[:] = 0
    mujoco.mj_forward(self.model, self.data)
    self.steps += 1

  def finite(self):
    return bool(np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all())

def default_policy():
    return ROOT / "logs/w1w_2_rough/terrain_good/policy_10000.onnx"


def parse_args():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--robot", choices=("w1w",), default="w1w")
  parser.add_argument("--stand", action="store_true", help="Validate default posture without an ONNX policy")
  parser.add_argument("--policy", "--onnx", dest="policy", type=Path,
                      default=None, help="Path to the ONNX policy")
  parser.add_argument("--map", choices=("flat", *MAPS), default="flat")
  parser.add_argument("--terrain-xml", type=Path)
  parser.add_argument("--output-dir", type=Path, default=None)
  parser.add_argument("--vx", type=float, default=0.0)
  parser.add_argument("--vy", type=float, default=0.0)
  parser.add_argument("--yaw", type=float, default=0.0)
  parser.add_argument("--height", type=float, default=DEFAULT_HEIGHT)
  parser.add_argument("--spawn", type=float, nargs=4, metavar=("X", "Y", "Z", "YAW"))
  parser.add_argument("--duration", type=float, default=0.0)
  parser.add_argument("--headless", action="store_true")
  gui = parser.add_mutually_exclusive_group()
  gui.add_argument("--gui", dest="gui", action="store_true", default=True,
                   help="Open the browser GUI (default)")
  gui.add_argument("--no-gui", dest="gui", action="store_false",
                   help="Use the native MuJoCo viewer")
  parser.add_argument("--gui-port", type=int, default=8765)
  parser.add_argument("--gui-fps", type=int, default=30,
                      help="Browser render target FPS (default: 30)")
  parser.add_argument("--no-open-browser", action="store_true")
  args = parser.parse_args()
  if args.headless:
    args.gui = False
  if not HEIGHT_RANGE[0] <= args.height <= HEIGHT_RANGE[1]:
    parser.error(f"--height must be in {HEIGHT_RANGE}")
  if args.duration < 0 or not np.isfinite([args.vx, args.vy, args.yaw, args.duration]).all():
    parser.error("Command/duration must be finite and duration nonnegative")
  if args.policy is None and not args.stand:
    args.policy = default_policy()
  return args


def main():
  args = parse_args()
  args.temporary_dir = None
  if args.output_dir is None:
    args.temporary_dir = tempfile.TemporaryDirectory(prefix="w1w_2_sim2sim_")
    args.output_dir = Path(args.temporary_dir.name)
    args.snapshot_path = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "himloco/w1w_2/gui_parameters.json"
  else:
    args.snapshot_path = args.output_dir / "gui_parameters.json"
  try:
    _run(args)
  finally:
    if args.temporary_dir is not None:
      args.temporary_dir.cleanup()


def _run(args):
  if args.gui and args.headless:
    raise SystemExit("--gui and --headless cannot be used together")
  if args.gui_fps <= 0:
    raise SystemExit("--gui-fps must be positive")
  if args.stand:
    args.vx = args.vy = args.yaw = 0.0
  scene, specs, selected_map = build_scene(args)
  model = mujoco.MjModel.from_xml_path(str(scene))
  spawn = tuple(args.spawn) if args.spawn else SPAWNS.get(selected_map, SPAWNS["flat"])
  if not args.spawn:
    spawn = (*spawn[:2], SPAWN_HEIGHT, spawn[3])
  policy = None if args.stand else args.policy.expanduser()
  player = Player(model, policy, spawn)
  commands = Commands(np.asarray([args.vx, args.vy, args.yaw, args.height], np.float32))
  print(f"[robot] {args.robot}\n[scene] {scene}\n[policy] {policy or 'default posture validation'}")
  print("[interface] HIMLoco estimator+actor | 58×6 -> 16 | Kp=80 Kd=2 | leg scale=.25 wheel scale=1.5")
  runtime = None
  if args.gui:
    spawns = {}
    for name in specs:
      x, y, z, yaw = spawn if name == selected_map else SPAWNS.get(name, SPAWNS["flat"])
      if not args.spawn:
        z = SPAWN_HEIGHT
      spawns[name] = {
        "position": [x, y, z],
        "quaternion": [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)],
      }
    config = make_runtime_config(
      gui=True, title="W1W_2 MuJoCo 验证", maps={name: "全地形挑战" if name == "all_terrain" else name for name in specs},
      map_spawns=spawns, kp=80., kd=2.,
      torque_limit=float(max(player.effort)),
      initial_position=spawns[selected_map]["position"],
      initial_quaternion=spawns[selected_map]["quaternion"],
      command=(max(abs(args.vx), 0.5), max(abs(args.vy), 0.5),
               max(abs(args.yaw), 1.0), args.height), height_range=HEIGHT_RANGE,
      port=args.gui_port, open_browser=not args.no_open_browser,
      render={"width": 960, "height": 720, "fps": args.gui_fps},
      snapshot_path=args.snapshot_path,
    )
    config["runtime_ui"]["pd_gains"] = PD_PROFILE
    config["runtime_ui"]["default_map"] = selected_map
    try:
      runtime = RuntimeControl(config, map_names=list(specs), base_body_name="base")
    except OSError as exc:
      # The panel wraps the original bind error; preserve unrelated failures.
      cause = exc
      while cause is not None and getattr(cause, "errno", None) != errno.EADDRINUSE:
        cause = cause.__cause__
      if cause is None:
        raise
      print(f"[port] {args.gui_port} 已被占用，自动选择空闲端口")
      config["runtime_ui"]["port"] = 0  # Let the OS bind an available port atomically.
      runtime = RuntimeControl(config, map_names=list(specs), base_body_name="base")
    print(f"[browser] {runtime.panel.url}  W/S 前后 | A/D 横移 | Q/E 转向 | 地图/重置/推力在面板中")
  else:
    print("[keys] W/S vx | A/D vy | Q/E yaw | X stop | Z/C height | R reset | P push | Space pause")
  viewer = None
  if not args.headless and not args.gui:
    from mujoco import viewer as mujoco_viewer

    viewer = mujoco_viewer.launch_passive(
      model, player.data, key_callback=commands.on_key
    )
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = player.base_id
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.8, 135.0, -20.0
  duration = args.duration or (20.0 if args.headless else 0.0)
  start = next_tick = time.perf_counter()
  simulated = 0.
  reported = -1
  while (viewer is None or viewer.is_running()) and (runtime is None or runtime.is_running()):
    elapsed = time.perf_counter() - start
    if duration and (simulated if args.headless else elapsed) >= duration:
      break
    with runtime.model_lock if runtime is not None else nullcontext():
      state = None
      if runtime is not None:
        runtime.update_command()
        state = runtime.runtime_control(model, player.data)
        command = runtime.config["command"]
        commands.value[:] = (command["linear_x"], command["linear_y"], command["yaw"], command["height"])
        if runtime.consume_reset():
          position = runtime.config["simulation"]["initial_position"]
          quat = runtime.config["simulation"]["initial_quaternion"]
          yaw = 2 * math.atan2(quat[3], quat[0])
          player.spawn = (*position, yaw)
          player.reset()
          runtime.reset_simulation_state()
      if commands.reset:
        player.reset()
        commands.reset = False
      if commands.push:
        player.push()
        commands.push = False
      if not commands.paused:
        player.step(commands.value, runtime=runtime, state=state)
        simulated += POLICY_DT
        if not player.finite():
          raise FloatingPointError("Non-finite simulation state")
    if viewer:
      viewer.sync()
    if int(elapsed) != reported:
      reported = int(elapsed)
      position = player.data.xpos[player.base_id].round(3)
      print(f"[state {elapsed:5.1f}s] pos={position} cmd={commands.value}")
    next_tick += POLICY_DT
    delay = next_tick - time.perf_counter()
    if delay > 0 and not args.headless:
      time.sleep(delay)
    elif delay < -POLICY_DT:
      next_tick = time.perf_counter()
  print(f"[done] simulated={simulated:.2f}s pos={player.data.xpos[player.base_id]} finite={player.finite()}")
  # GLFW teardown in MuJoCo 3.x can segfault on this NVIDIA/X11 desktop after
  # viewer.sync(). Exit the one-shot GUI process before Python destroys it.
  if viewer:
    sys.stdout.flush()
    sys.stderr.flush()
    if args.temporary_dir is not None:
      args.temporary_dir.cleanup()
    os._exit(0)
  if runtime is not None:
    runtime.close()


if __name__ == "__main__":
  main()
