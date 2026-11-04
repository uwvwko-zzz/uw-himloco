"""Offline URDF collision-clearance check; does not import Isaac Gym.

Run: python legged_gym/envs/go2_stand/geometry.py
Primitive collision shapes are evaluated analytically. This is a geometry
check, not a simulation or proof of dynamically stable standing.
"""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation


def _vector(element, name):
    return np.fromstring(element.get(name, "0 0 0"), sep=" ") if element is not None else np.zeros(3)


def _origin(element):
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("xyz", _vector(element, "rpy")).as_matrix()
    transform[:3, 3] = _vector(element, "xyz")
    return transform


def check_pose(urdf_path, angles, pitch, height):
    root = ET.parse(urdf_path).getroot()
    transforms = {"base": np.eye(4)}
    transforms["base"][:3, :3] = Rotation.from_euler("y", pitch).as_matrix()
    transforms["base"][2, 3] = height
    pending = list(root.findall("joint"))
    while pending:
        previous = len(pending)
        for joint in pending[:]:
            parent = joint.find("parent").get("link")
            if parent not in transforms:
                continue
            rotation = np.eye(4)
            if joint.get("type") == "revolute":
                angle = angles[joint.get("name")]
                limits = joint.find("limit")
                if not float(limits.get("lower")) <= angle <= float(limits.get("upper")):
                    raise ValueError("Joint exceeds URDF limits: " + joint.get("name"))
                rotation[:3, :3] = Rotation.from_rotvec(_vector(joint.find("axis"), "xyz") * angle).as_matrix()
            child = joint.find("child").get("link")
            transforms[child] = transforms[parent] @ _origin(joint.find("origin")) @ rotation
            pending.remove(joint)
        if len(pending) == previous:
            raise ValueError("Unsupported or disconnected URDF tree")
    lower = {}
    com_sum = np.zeros(3)
    total_mass = 0.0
    unsupported = []
    for link in root.findall("link"):
        name = link.get("name")
        inertial = link.find("inertial")
        if inertial is not None:
            mass = float(inertial.find("mass").get("value"))
            com_sum += mass * (transforms[name] @ _origin(inertial.find("origin")))[:3, 3]
            total_mass += mass
        for collision in link.findall("collision"):
            transform = transforms[name] @ _origin(collision.find("origin"))
            z, row = transform[2, 3], transform[2, :3]
            geometry = collision.find("geometry")
            sphere, box, cylinder = (geometry.find(kind) for kind in ("sphere", "box", "cylinder"))
            if sphere is not None:
                minimum = z - float(sphere.get("radius"))
            elif box is not None:
                minimum = z - np.sum(np.abs(row) * _vector(box, "size") / 2)
            elif cylinder is not None:
                minimum = z - float(cylinder.get("radius")) * np.linalg.norm(row[:2]) \
                          - float(cylinder.get("length")) / 2 * abs(row[2])
            else:
                unsupported.append(name)
                continue
            lower[name] = min(lower.get(name, float("inf")), float(minimum))
    feet = {name: transforms[name][:3, 3].tolist() for name in ("RL_foot", "RR_foot")}
    com = com_sum / total_mass
    return {
        "collision_min_z": lower, "rear_foot_centers": feet,
        "world_com": com.tolist(), "mass": total_mass,
        "com_to_rear_midpoint_x": float(com[0] - np.mean([v[0] for v in feet.values()])),
        "min_nonfoot_clearance": min(z for name, z in lower.items() if name not in feet),
        "unsupported_collision_links": unsupported,
    }


def configured_pose():
    # Load the configuration constants without importing the environment package.
    import ast
    config_path = Path(__file__).with_name("go2_stand_config.py")
    tree = ast.parse(config_path.read_text())
    cfg = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Go2StandCfg")
    values = {}
    for section in ("init_state", "motion"):
        node = next(n for n in cfg.body if isinstance(n, ast.ClassDef) and n.name == section)
        for assignment in node.body:
            if isinstance(assignment, ast.Assign):
                name = assignment.targets[0].id
                if name in ("default_joint_angles", "stand_pitch", "stand_height"):
                    values[name] = ast.literal_eval(assignment.value)
    return values


if __name__ == "__main__":
    constants = configured_pose()
    repo = Path(__file__).resolve().parents[3]
    report = check_pose(repo / "resources/robots/go2/urdf/go2_description.urdf",
                        constants["default_joint_angles"], constants["stand_pitch"],
                        constants["stand_height"])
    print(json.dumps(report, indent=2))
    assert not report["unsupported_collision_links"], "Unverified collision shapes"
    assert report["min_nonfoot_clearance"] > 0.02, "Non-foot geometry is too close to ground"
    assert all(abs(report["collision_min_z"][name]) < 0.01 for name in ("RL_foot", "RR_foot"))
    assert abs(report["com_to_rear_midpoint_x"]) < 0.02
