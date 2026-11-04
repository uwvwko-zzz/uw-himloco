"""Interactive 10f ONNX player using uwvwko-zzz/mujoco-gui's runtime_control.

python mujoco/ten_f/play_gui.py --onnx=policies/v2/policy_5000.onnx
"""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import time
import xml.etree.ElementTree as ET

# The browser renderer uses a hidden GLFW window on the user's desktop.
os.environ.setdefault('MUJOCO_GL', 'glfw')
import mujoco
import numpy as np
import onnxruntime as ort
from runtime_control import (
    ActionSpec, MapSpec, ParameterSpec, PositionPDAdapter, RuntimeScene,
    bundled_map_specs, make_runtime_config, make_standard_robot_cameras,
    standard_camera_options,
)

HERE = Path(__file__).resolve().parent
DEFAULT_POLICY = HERE/'policies/jqg_framework_20261011/iteration_5000/policy_5000.onnx'
CONTACT = {'contype':'1', 'conaffinity':'2', 'friction':'1 0.005 0.0001', 'condim':'3'}


def build_him_observation(adapter, model, data, command, **context):
    command = np.asarray(command,dtype=np.float32)
    if command.shape != (4,):
        raise ValueError('command must be [vx, vy, yaw_rate, height]')
    scales = adapter.policy_config['obs_scales']
    rotation = data.xmat[adapter.base_id].reshape(3,3)
    low,high = adapter.policy_config['height_range']
    height = (np.clip(command[3],low,high)-(low+high)/2)/((high-low)/2)
    frame = np.concatenate((
        command[:3]*[scales['lin_vel'],scales['lin_vel'],scales['ang_vel']],
        data.sensor('Body_Gyro').data*scales['ang_vel'],
        rotation.T@np.array([0.,0.,-1.]),
        (data.qpos[adapter.qpos_adr]-adapter.default_positions)*scales['dof_pos'],
        data.qvel[adapter.qvel_adr]*scales['dof_vel'],
        adapter.last_action,[height],
    )).astype(np.float32)
    adapter.history[46:] = adapter.history[:-46].copy()
    adapter.history[:46] = frame
    np.clip(adapter.history,-adapter.policy_config['clip_observations'],
            adapter.policy_config['clip_observations'],out=adapter.history)
    return adapter.history[None].copy()


class TenFAdapter(PositionPDAdapter):
    def __init__(self, config):
        self.policy_config = config
        self.history = np.zeros(276,dtype=np.float32)
        self.base_id = None
        super().__init__(
            root_body_name='BASE', expected_dimensions=(19,18,12),
            joint_names=config['joint_names'],default_positions=config['default_angles'],
            kp=np.full(12,config['kp']),kd=np.full(12,config['kd']),
            action_scale=config['action_scale'],observation_builder=build_him_observation,
            torque_limit_reference=120.,
        )

    def bind(self, model):
        super().bind(model)
        self.base_id = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'BASE')
        if mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SENSOR,'Body_Gyro') < 0:
            raise ValueError('10f model must provide Body_Gyro sensor')

    def reset_policy_state(self):
        super().reset_policy_state()
        self.history.fill(0.)


def make_maps(directory, custom_map=None):
    """Same nine-riser geometry as batch validation, without thin-box thickening."""
    maps,labels = {},{}
    for name,height in [('flat',0.),('stairs_5cm',.05),('stairs_10cm',.10),
                        ('stairs_15cm',.15),('stairs_20cm',.20)]:
        root = ET.Element('mujoco',model=name)
        world = ET.SubElement(root,'worldbody')
        ET.SubElement(world,'geom',name='floor',type='plane',size='20 20 .1',
                      rgba='.28 .33 .38 1',**CONTACT)
        if height:
            for step in range(9):
                top = (step+1)*height
                ET.SubElement(world,'geom',name='stair_'+str(step),type='box',
                              pos='{} 0 {}'.format(1.45+step*.30,top/2),
                              size='.15 2 {}'.format(top/2),
                              rgba='.55 .60 .68 1',**CONTACT)
            ET.SubElement(world,'geom',name='top_landing',type='box',
                          pos='6 0 {}'.format(9*height/2),
                          size='2 2 {}'.format(9*height/2),rgba='.55 .60 .68 1',**CONTACT)
        path = Path(directory)/(name+'.xml')
        ET.ElementTree(root).write(str(path),encoding='unicode')
        maps[name] = MapSpec(path,minimum_box_half_thickness=0.)
        labels[name] = '平地' if not height else '{}cm 楼梯'.format(round(height*100))
    for name,spec in bundled_map_specs(('race_track','cross_slope','perlin_rough')).items():
        maps[name] = replace(spec,contact_params=CONTACT)
    labels.update(race_track='竞速赛道',cross_slope='交叉坡道',perlin_rough='崎岖地形')
    if custom_map is not None:
        maps['custom'] = MapSpec(custom_map,contact_params=CONTACT,minimum_box_half_thickness=0.)
        labels['custom'] = '自定义地图'
    return maps,labels


def gui_config(config, labels, args):
    spawns = {name:{'position':[0.,0.,.42],'quaternion':[1.,0.,0.,0.]} for name in labels}
    low,high = config['height_range']
    result = make_runtime_config(
        gui=not args.headless,title='10f · ONNX 狗狗控制台',maps=labels,map_spawns=spawns,
        kp=config['kp'],kd=config['kd'],torque_limit=120.,initial_position=[0.,0.,.42],
        command=(1.,.30,1.,config['height_command']),height_range=(low,high),
        port=args.gui_port,open_browser=not args.no_open_browser,
        cameras=standard_camera_options(prefix='ten_f'),
        render={'width':640,'height':360,'fps':args.fps,'jpeg_quality':75},
        tracking_camera={'camera_distance':3.,'camera_azimuth':135.,'camera_elevation':-22.},
        parameters=[
            ParameterSpec('linear_x','W/S 前后速度',0.,1.2,.05,1.,group='commands'),
            ParameterSpec('linear_y','A/D 横移速度',0.,1.,.01,.30,group='commands'),
            ParameterSpec('yaw','Q/E 转向速度',0.,3.14,.01,1.,group='commands'),
            ParameterSpec('height','站立高度',low,high,.005,config['height_command'],group='commands'),
            ParameterSpec('torque_limit','各关节力矩上限 (N·m)',0.,120.,5.,120.),
        ],
        actions=[ActionSpec('reset_key','重置 (T)','t'),
                 ActionSpec('stop_key','停止运动 (X)','x','danger'),
                 ActionSpec('pause','暂停 / 继续 (P)','p')],
        randomization={'kp':[config['kp']*.85,config['kp']*1.15],
                       'kd':[config['kd']*.85,config['kd']*1.2],'torque_limit':[102.,120.],
                       'motor_strength':[.85,1.15],'motor_delay_ms':[0.,15.],
                       'mass_scale':[.9,1.1],'payload_mass':[-1.,3.],
                       'friction_scale':[.65,1.25],'gravity_z':[-10.1,-9.5]},
        push={'force_range':[40.,100.],'duration_range':[.1,.25]},
    )
    result['runtime_ui']['default_map'] = args.map
    return result


class GuiPlayer:
    """One simulation step shared by the interactive loop and integration checks."""
    def __init__(self, scene, policy_path, config):
        self.scene,self.config = scene,config
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.policy = ort.InferenceSession(str(policy_path),sess_options=options,
                                           providers=['CPUExecutionProvider'])
        inputs,outputs = self.policy.get_inputs(),self.policy.get_outputs()
        if len(inputs)!=1 or len(outputs)!=1 or inputs[0].shape[-1]!=276 or outputs[0].shape[-1]!=12:
            raise ValueError('Expected full HIM ONNX policy: history[batch,276] -> actions[batch,12]')
        self.input,self.output = inputs[0].name,outputs[0].name
        self.action = np.zeros(12,dtype=np.float32)
        self.command = np.zeros(4,dtype=np.float32)
        self.command[3] = config['height_command']
        self.count = 0
        self.paused = False
        self.reset_count = 0
        self.total_steps = 0
        self.metrics_wall = time.monotonic()
        self.metrics_steps = 0
        self.metrics_frames = 0
        self.render_fps = 0.
        self.scene.model.opt.timestep = config['sim_dt']
        self.reset()
        if scene.runtime.panel is not None:
            panel = scene.runtime.panel
            panel.html = panel.html.replace('</body>', '''
<script>
const status=document.createElement('div');status.style.cssText='padding:12px;color:#72efdd;font-size:14px';
document.querySelector('.viewer').append(status);
setInterval(()=>fetch('/api/state').then(r=>r.json()).then(s=>{
if(s.control_mode!==undefined)status.textContent=`${s.control_mode} | 命令 ${s.command_vx.toFixed(2)} m/s | 实际 ${s.actual_vx.toFixed(2)} m/s | 仿真倍率 ${s.real_time_factor.toFixed(2)}x | 画面 ${s.render_fps.toFixed(1)} FPS`;
}).catch(()=>{}),250);
</script></body>''')

    def stop_motion(self):
        runtime = self.scene.runtime
        if runtime.panel is not None:
            # Stop held keys, keeping the speed sliders ready for the next
            # key press. sync_stop_to_panel() would zero their magnitudes.
            with runtime.panel.lock:
                runtime.panel.pressed_keys.clear()
        for name in ('linear_x','linear_y','yaw'):
            runtime.config['command'][name] = 0.
        self.command[:3] = 0.

    def reset(self):
        self.stop_motion()
        self.scene.adapter.reset(self.scene.model,self.scene.data,self.scene.runtime.config)
        self.scene.runtime.reset_simulation_state()
        self.action.fill(0.)
        self.count = 0
        self.reset_count += 1

    def step(self, command_override=None):
        runtime,model,data = self.scene.runtime,self.scene.model,self.scene.data
        with runtime.model_lock:
            runtime.update_command()
            state = runtime.runtime_control(model,data)
            actions = runtime.consume_actions()
            if 'stop_key' in actions:
                self.stop_motion()
            if 'pause' in actions:
                self.paused = not self.paused
                self.stop_motion()
                print('[GUI] {}'.format('已暂停' if self.paused else '继续运行'),flush=True)
            if runtime.consume_reset() or 'reset_key' in actions:
                self.reset()
            cmd = runtime.config['command']
            self.command[:] = [cmd['linear_x'],cmd['linear_y'],cmd['yaw'],cmd['height']]
            if command_override is not None:
                self.command[:] = command_override
            if self.paused:
                self.publish_metrics()
                return
            if self.count%self.config['decimation'] == 0:
                observation = self.scene.adapter.build_observation(model,data,self.command)
                raw = self.policy.run([self.output],{self.input:observation})[0]
                if raw.shape != (1,12) or not np.isfinite(raw).all():
                    raise ValueError('Policy returned invalid actions')
                self.action[:] = np.clip(raw[0],-self.config['clip_actions'],self.config['clip_actions'])
            self.scene.adapter.apply_control(model,data,self.action,state)
            runtime.apply_external_forces(model,data)
            mujoco.mj_step(model,data)
            mujoco.mj_forward(model,data)
            self.count += 1
            self.total_steps += 1
            self.publish_metrics()

    def publish_metrics(self):
        runtime = self.scene.runtime
        now = time.monotonic()
        elapsed = now-self.metrics_wall
        if runtime.panel is None or elapsed<.5:
            return
        factor = (self.total_steps-self.metrics_steps)*self.config['sim_dt']/elapsed
        rotation = self.scene.data.xmat[self.scene.adapter.base_id].reshape(3,3)
        velocity = rotation.T@self.scene.data.qvel[:3]
        mode = '暂停' if self.paused else 'RL 控制（ONNX）'
        with runtime.panel.lock:
            frames = runtime.panel.frame_sequence
            self.render_fps = (frames-self.metrics_frames)/elapsed
            runtime.panel.state.update(control_mode=mode,command_vx=float(self.command[0]),
                                       actual_vx=float(velocity[0]),real_time_factor=float(factor),
                                       render_fps=float(self.render_fps))
        self.metrics_frames = frames
        self.metrics_wall,self.metrics_steps = now,self.total_steps


def main(argv=None):
    parser = argparse.ArgumentParser(description='10f ONNX 浏览器 GUI：WASD 移动，Q/E 转向，T 重置，X 停止，P 暂停')
    parser.add_argument('--onnx','--policy',dest='onnx',type=Path,default=DEFAULT_POLICY)
    parser.add_argument('--gui',action='store_true',help='兼容 sim2sim.py --gui；本入口默认启用 GUI')
    parser.add_argument('--gui-port',type=int,default=8765)
    parser.add_argument('--fps',type=int,default=60,help='画面目标帧率，默认 60，范围 1--120')
    parser.add_argument('--map',default='flat')
    parser.add_argument('--custom-map',type=Path)
    parser.add_argument('--no-open-browser',action='store_true')
    parser.add_argument('--headless',action='store_true',help='关闭 GUI，短时检查推理与控制管道')
    parser.add_argument('--duration',type=float,default=None,help='运行秒数，默认持续运行直到关闭面板或 Ctrl+C')
    parser.add_argument('--output',type=Path,help='保存运行摘要 JSON')
    args = parser.parse_args(argv)
    if not 1 <= args.fps <= 120:
        parser.error('--fps 必须在 1--120 之间')
    args.onnx = args.onnx.expanduser().resolve()
    if not args.onnx.is_file() or args.onnx.suffix.lower()!='.onnx':
        parser.error('--onnx 必须指向存在的 ONNX 文件')
    if args.custom_map is not None:
        args.custom_map = args.custom_map.expanduser().resolve()
        if not args.custom_map.is_file():
            parser.error('找不到自定义地图')
    if args.duration is not None and args.duration<=0:
        parser.error('--duration 必须大于 0')
    if args.headless and args.duration is None:
        args.duration = 5.
    sidecar = args.onnx.parent/'config.json'
    config = json.loads((sidecar if sidecar.is_file() else HERE/'config.json').read_text())
    with tempfile.TemporaryDirectory(prefix='ten_f_gui_maps_') as directory:
        maps,labels = make_maps(directory,args.custom_map)
        if args.map not in maps:
            parser.error('可选地图：'+', '.join(maps))
        runtime_config = gui_config(config,labels,args)
        adapter = TenFAdapter(config)
        with RuntimeScene.for_adapter(adapter,HERE/'10f.xml',maps,runtime_config,
                                      robot_cameras=make_standard_robot_cameras(prefix='ten_f')) as scene:
            player = GuiPlayer(scene,args.onnx,config)
            print('[GUI] ONNX: {}'.format(args.onnx),flush=True)
            print('[GUI] 浏览器中按住 W/S 前后、A/D 横移、Q/E 转向；松键停止；T 重置、X 停止、P 暂停。',flush=True)
            print('[GUI] Ctrl+C 或面板“关闭页面”退出。',flush=True)
            start = time.monotonic()
            deadline = start
            try:
                while scene.runtime.is_running() and (args.duration is None or time.monotonic()-start<args.duration):
                    player.step()
                    # Keep a wall-clock deadline instead of adding sleep and
                    # rendering delays to every 5ms physics step.
                    deadline += config['sim_dt']
                    now = time.monotonic()
                    if now-deadline>.25:
                        deadline = now
                    time.sleep(max(0.,deadline-now))
            except KeyboardInterrupt:
                pass
            finally:
                summary = {'policy':str(args.onnx),'backend':'ONNX Runtime CPU',
                           'control_source':'RL',
                           'wall_time_s':time.monotonic()-start,
                           'cumulative_sim_time_s':player.total_steps*config['sim_dt'],
                           'map':scene.runtime.maps.active_map,'sim_time_s':float(scene.data.time),
                           'simulation_steps':player.count,'resets':player.reset_count,
                           'browser_render_failed':scene.runtime.browser_render_failed,
                           'render_fps':player.render_fps,
                           'final_position':scene.data.qpos[:3].tolist()}
                if args.output:
                    args.output.parent.mkdir(parents=True,exist_ok=True)
                    args.output.write_text(json.dumps(summary,indent=2)+'\n')
                print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
