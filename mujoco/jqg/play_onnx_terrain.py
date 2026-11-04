#!/usr/bin/env python3
"""Run the 00000JQG ONNX policy with portable runtime maps and browser UI."""

from pathlib import Path
import sys
import tempfile

import mujoco

from play_onnx import KeyboardController, main


MUJOCO_TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(MUJOCO_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(MUJOCO_TOOLS_DIR))

from mujoco_gui import (  # noqa: E402
    MapSpec,
    RuntimeKeyboardMixin,
    compose_scene,
)


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
MAP_DIR = MUJOCO_TOOLS_DIR / "mujoco_gui" / "maps"
JQG_XML = PROJECT_ROOT / "resources/robots/00000JQG/jqg.xml"
TERRAIN_CONFIG = SCRIPT_DIR / "config_terrain.yaml"

ROBOT_BODY_NAME = "base_link"
ROBOT_FRONT_CAMERA = "robot_front_camera"
ROBOT_TOP_CAMERA = "robot_top_camera"

MAP_XML_PATHS = {
    "rc26_track": MAP_DIR / "26rc_track.xml",
    "race_track": MAP_DIR / "race_track.xml",
    "stairs": MAP_DIR / "stairs.xml",
    "cross_stairs": MAP_DIR / "cross_stairs.xml",
    "cross_slope": MAP_DIR / "cross_slope.xml",
    "google_barkour": MAP_DIR / "google_barkour.xml",
    "gap_jump": MAP_DIR / "gap_jump.xml",
    "hurdles": MAP_DIR / "hurdles.xml",
    "suspended_steps": MAP_DIR / "suspended_steps.xml",
    "perlin_rough": MAP_DIR / "perlin_rough.xml",
    "dynamic_obstacles": MAP_DIR / "dynamic_obstacles.xml",
}

MAP_SPECS = {
    name: (
        MapSpec(path, exclude_bodies=("trunk",))
        if name == "rc26_track" else MapSpec(path)
    )
    for name, path in MAP_XML_PATHS.items()
}

ROBOT_CAMERAS = (
    {
        "name": ROBOT_FRONT_CAMERA,
        "mode": "fixed",
        "pos": "0.20 0 0.45",
        "xyaxes": "0 -1 0 0.242536 0 0.970143",
        "fovy": "75",
    },
    {
        "name": ROBOT_TOP_CAMERA,
        "mode": "fixed",
        "pos": "-0.75 0 0.95",
        "xyaxes": "0 -1 0 0.707107 0 0.707107",
        "fovy": "70",
    },
)


class TerrainKeyboardController(RuntimeKeyboardMixin, KeyboardController):
    """Small JQG adapter around the robot-independent RuntimeControl core."""

    GLFW_KEY_O = 79
    GLFW_KEY_P = 80
    GLFW_KEY_I = 73
    GLFW_KEY_SPACE = 32

    help_text = (
        "O: 启用机器人上方前视固定摄像头，"
        "I: 启用机器人后上方固定摄像头，P: 退出固定摄像头\n"
        "空格: 给机身施加一次随机水平推力，测试抗扰稳定性"
    )

    def __init__(self, config):
        super().__init__(config)
        self.setup_runtime_control(
            config,
            map_names=MAP_SPECS,
            base_body_name=ROBOT_BODY_NAME,
            dynamic_obstacle_map="dynamic_obstacles",
        )
        self.fixed_camera = None
        self.camera_changed = False

    def key_callback(self, keycode):
        if keycode == self.GLFW_KEY_SPACE:
            self.runtime.request_push()
            return
        if keycode == self.GLFW_KEY_O:
            self.fixed_camera = ROBOT_FRONT_CAMERA
            self.camera_changed = True
            return
        if keycode == self.GLFW_KEY_I:
            self.fixed_camera = ROBOT_TOP_CAMERA
            self.camera_changed = True
            return
        if keycode == self.GLFW_KEY_P:
            self.fixed_camera = None
            self.camera_changed = True
            return
        super().key_callback(keycode)
        if keycode in (self.GLFW_KEY_R, self.GLFW_KEY_F, self.GLFW_KEY_Z):
            self.runtime.sync_height_to_panel()
        elif keycode == self.GLFW_KEY_X:
            self.runtime.sync_stop_to_panel()


def setup_terrain_viewer(viewer, model, data, keyboard):
    """Hook reserved for robot-specific native-viewer setup."""


def update_robot_overhead_camera(viewer, model, data, keyboard):
    fixed_camera = getattr(keyboard, "fixed_camera", None)
    if fixed_camera is not None:
        camera_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA, fixed_camera
        )
        if camera_id >= 0:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = camera_id
            keyboard.camera_changed = False
        return
    if not getattr(keyboard, "camera_changed", False):
        return
    base_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, ROBOT_BODY_NAME
    )
    if base_id >= 0:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = base_id
        viewer.cam.distance = 1.7
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -20
    keyboard.camera_changed = False


def build_combined_xml(output_path):
    """Compatibility wrapper used by tests and existing external scripts."""
    return compose_scene(
        JQG_XML,
        MAP_SPECS,
        output_path,
        robot_body_name=ROBOT_BODY_NAME,
        robot_cameras=ROBOT_CAMERAS,
    )


def run():
    with tempfile.TemporaryDirectory(prefix="jqg_mujoco_terrain_") as temp_dir:
        combined_xml = Path(temp_dir) / "jqg_terrain.xml"
        build_combined_xml(combined_xml)
        main(
            default_config=TERRAIN_CONFIG,
            model_override=combined_xml,
            keyboard_cls=TerrainKeyboardController,
            camera_update=update_robot_overhead_camera,
            setup_viewer=setup_terrain_viewer,
        )


if __name__ == "__main__":
    run()
