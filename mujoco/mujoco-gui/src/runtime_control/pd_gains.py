"""Describe position-controller gains without changing control semantics."""
import math


def make_pd_gain_profile(joint_names, kp, kd, kp_reference, kd_reference):
    names = list(joint_names)
    def values(value):
        if isinstance(value, (int, float)):
            return [float(value)] * len(names)
        return [float(v) for v in value]
    p, d = values(kp), values(kd)
    if not names or len(p) != len(names) or len(d) != len(names):
        raise ValueError("PD gains must match joint names")
    refs = [float(kp_reference), float(kd_reference)]
    if any(not math.isfinite(v) or v <= 0 for v in refs):
        raise ValueError("PD references must be finite and positive")
    if any(not math.isfinite(v) or v < 0 for v in p + d):
        raise ValueError("PD gains must be finite and nonnegative")
    rows = [dict(label=str(name), kp=a, kd=b) for name, a, b in zip(names, p, d)]
    if len(set(zip(p, d))) == 1:
        rows = [dict(label="全部位置控制关节（%d 个）" % len(names), kp=p[0], kd=d[0])]
    joints = [dict(label=str(name), kp=a, kd=b,
                   kp_key="pd_kp_%d" % i, kd_key="pd_kd_%d" % i)
              for i, (name, a, b) in enumerate(zip(names, p, d))]
    return dict(kp_reference=refs[0], kd_reference=refs[1], rows=rows, joints=joints)


def pd_gain_rows(profile, state):
    """Actual gains before the independent motor-strength multiplier."""
    kp, kd = resolve_pd_gains(profile, state)
    return [dict(label=joint["label"], kp=p, kd=d)
            for joint, p, d in zip(profile["joints"], kp, kd)]



def resolve_pd_gains(profile, state):
    """Per-joint base gains multiplied by the global reference ratio."""
    joints = profile["joints"]
    return ([state.get(j["kp_key"], j["kp"]) * state.get("kp", profile["kp_reference"]) / profile["kp_reference"] for j in joints],
            [state.get(j["kd_key"], j["kd"]) * state.get("kd", profile["kd_reference"]) / profile["kd_reference"] for j in joints])


def resolve_velocity_gains(profile, state):
    return [state.get("pd_velocity_kp_%d" % i, row["kp"]) *
            (state.get(row["state_key"], row["kp"]) / row["kp"] if row.get("state_key") else 1.)
            for i, row in enumerate(profile.get("velocity_gains", []))]


def gain_controls(profile):
    """Validated panel bounds/defaults for independent motor controls."""
    result = []
    for joint in profile.get("joints", []):
        for gain, upper, step in [("kp", 250., 1.), ("kd", 15., .1)]:
            value = joint[gain]
            result.append(dict(key=joint[gain+"_key"], value=value,
                               minimum=0., maximum=max(upper, value*2), step=step))
    for i, row in enumerate(profile.get("velocity_gains", [])):
        result.append(dict(key="pd_velocity_kp_%d" % i, value=row["kp"],
                           minimum=0., maximum=max(5., row["kp"]*2), step=.05))
    return result
