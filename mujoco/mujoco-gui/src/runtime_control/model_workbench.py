"""Local MJCF inspection, validated editing and browser rendering."""

import argparse
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
import webbrowser
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .panel import encode_rgb_jpeg
from .runtime import apply_browser_camera_moves
from .urdf_gui import _dialog, _open_directory
from .urdf_converter import convert_urdf


COMPILE_LOCK = threading.Lock()
RENDER_PRESETS = {
    'smooth': (960, 720, 88, 60),
    'hd': (1440, 1080, 95, 60),
    'ultra': (1920, 1440, 97, 60),
}
FIELDS = {
    'body': {'pos': 3, 'quat': 4, 'mass': 1, 'diaginertia': 3},
    'joint': {'range': 2, 'damping': 1, 'frictionloss': 1, 'armature': 1},
    'geom': {'pos': 3, 'quat': 4, 'size': None, 'rgba': 4, 'friction': 3,
             'contype': 1, 'conaffinity': 1},
    'actuator': {'ctrlrange': 2, 'forcerange': 2, 'gear': 6},
}


class ModelDocument:
    def __init__(self, import_dir=None):
        self.lock = threading.RLock()
        self.model = None
        self.data = None
        self.source = None
        self.root = None
        self.version = 0
        self.dirty = False
        self.selected_body = -1
        self.converted_path = None
        self.import_dir = Path(import_dir or 'generated/workbench_imports').expanduser().resolve()

    def load(self, path):
        source = Path(path).expanduser().resolve()
        original_source = source
        converted_path = None
        if not source.is_file() or source.suffix.lower() not in {'.xml', '.urdf'}:
            raise ValueError('请选择存在的 XML 或 URDF 文件')
        if source.suffix.lower() == '.urdf':
            import_root = self.import_dir
            import_root.mkdir(parents=True, exist_ok=True)
            directory = Path(tempfile.mkdtemp(prefix=source.stem + '-', dir=str(import_root)))
            converted_path = directory / (source.stem + '.xml')
            with COMPILE_LOCK:
                convert_urdf(source, converted_path)
            source = converted_path
        with COMPILE_LOCK:
            model = mujoco.MjModel.from_xml_path(str(source))
            with tempfile.TemporaryDirectory(prefix='model-workbench-') as directory:
                canonical = Path(directory) / 'model.xml'
                mujoco.mj_saveLastXML(str(canonical), model)
                root = ET.parse(canonical).getroot()
        compiler = root.find('compiler')
        if compiler is None:
            compiler = ET.SubElement(root, 'compiler')
        for attribute in ('meshdir', 'texturedir'):
            compiler.set(attribute, str((source.parent / compiler.get(attribute, '')).resolve()))
        with self.lock:
            self.source = original_source
            self.converted_path = converted_path
            self.root = root
            self._commit(model)
            self.dirty = False
            self.selected_body = -1
        return self.snapshot()

    def _commit(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        mujoco.mj_forward(model, self.data)
        self.version += 1

    def _elements(self, kind, root=None):
        root = self.root if root is None else root
        world = root.find('worldbody')
        if kind == 'body':
            return list(world.iter('body'))
        if kind == 'joint':
            return [element for element in world.iter() if element.tag in {'joint', 'freejoint'}]
        if kind == 'geom':
            return list(world.iter('geom'))
        actuator = root.find('actuator')
        return [] if actuator is None else list(actuator)

    def snapshot(self):
        with self.lock:
            if self.model is None:
                return {'loaded': False}
            model = self.model
            objects = []
            for kind in FIELDS:
                object_type = getattr(mujoco.mjtObj, 'mjOBJ_' + kind.upper())
                for index, element in enumerate(self._elements(kind)):
                    object_id = index + 1 if kind == 'body' else index
                    name = mujoco.mj_id2name(model, object_type, object_id) or '%s_%d' % (kind, object_id)
                    if kind == 'body':
                        body_id = object_id
                        values = {'pos': model.body_pos[object_id].tolist(), 'quat': model.body_quat[object_id].tolist(),
                                  'mass': [float(model.body_mass[object_id])], 'diaginertia': model.body_inertia[object_id].tolist()}
                    elif kind == 'joint':
                        body_id = int(model.jnt_bodyid[object_id])
                        dof = int(model.jnt_dofadr[object_id])
                        values = {'range': model.jnt_range[object_id].tolist(),
                                  **{key: [float(getattr(model, 'dof_' + key)[dof])] for key in ('damping', 'frictionloss', 'armature')}}
                    elif kind == 'geom':
                        body_id = int(model.geom_bodyid[object_id])
                        values = {key: np.atleast_1d(getattr(model, 'geom_' + key)[object_id]).tolist() for key in FIELDS[kind]}
                    else:
                        body_id = -1
                        values = {key: np.atleast_1d(getattr(model, 'actuator_' + key)[object_id]).tolist() for key in FIELDS[kind]}
                    editable = list(FIELDS[kind])
                    if kind == 'joint' and element.get('type') in {'free', 'ball'} or element.tag == 'freejoint':
                        editable = []
                    if kind == 'geom' and element.get('type') in {'mesh', 'hfield'}:
                        editable.remove('size')
                    pose = None
                    if kind == 'joint' and model.jnt_type[object_id] in {mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE}:
                        limited = bool(model.jnt_limited[object_id])
                        sliding = model.jnt_type[object_id] == mujoco.mjtJoint.mjJNT_SLIDE
                        bounds = model.jnt_range[object_id].tolist() if limited else ([-1., 1.] if sliding else [-math.pi, math.pi])
                        pose = {'minimum': bounds[0], 'maximum': bounds[1], 'limited': limited,
                                'unit': 'm' if sliding else 'rad',
                                'value': float(self.data.qpos[model.jnt_qposadr[object_id]])}
                    objects.append({'kind': kind, 'index': index, 'id': object_id, 'name': name, 'pose': pose,
                                    'body': body_id, 'parent': int(model.body_parentid[body_id]) if body_id > 0 else 0,
                                    'type': element.get('type', element.tag), 'values': values, 'editable': editable})
            return {'loaded': True, 'source': str(self.source), 'converted_path': str(self.converted_path) if self.converted_path else None,
                    'dirty': self.dirty, 'version': self.version,
                    'stats': {'bodies': model.nbody - 1, 'joints': model.njnt, 'actuators': model.nu,
                              'geoms': model.ngeom, 'mass': float(model.body_mass.sum())}, 'objects': objects}

    def set_pose(self, joint=None, value=None, reset=False, version=None):
        with self.lock:
            if self.model is None:
                raise ValueError('请先加载模型')
            if version is not None and int(version) != self.version:
                raise ValueError('模型已更新，请重新加载关节滑块')
            if reset:
                self.data.qpos[:] = self.model.qpos0
            else:
                joint = int(joint)
                if joint < 0 or joint >= self.model.njnt or self.model.jnt_type[joint] not in {mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE}:
                    raise ValueError('仅支持旋转和移动关节的姿态滑块')
                value = float(value)
                if not math.isfinite(value):
                    raise ValueError('关节值必须为有限数值')
                if self.model.jnt_limited[joint]:
                    lower, upper = self.model.jnt_range[joint]
                    value = float(np.clip(value, lower, upper))
                self.data.qpos[self.model.jnt_qposadr[joint]] = value
            self.data.qvel[:] = 0
            mujoco.mj_forward(self.model, self.data)
            return {'ok': True}

    def edit(self, kind, index, updates):
        with self.lock:
            if self.model is None or kind not in FIELDS:
                raise ValueError('请先加载模型并选择对象')
            index = int(index)
            objects = [item for item in self.snapshot()['objects'] if item['kind'] == kind]
            if index < 0 or index >= len(objects) or not updates:
                raise ValueError('无效对象或空修改')
            root = deepcopy(self.root)
            element = self._elements(kind, root)[index]
            for key, raw in updates.items():
                if key not in objects[index]['editable']:
                    raise ValueError('不可编辑的属性: ' + key)
                values = [float(value) for value in raw]
                count = FIELDS[kind][key]
                if not values or (count is not None and len(values) != count) or not all(math.isfinite(value) for value in values):
                    raise ValueError('属性维度或数值无效: ' + key)
                if key in {'mass', 'diaginertia'} and any(value <= 0 for value in values):
                    raise ValueError('质量和主惯量必须大于 0')
                if key in {'damping', 'frictionloss', 'armature', 'friction'} and any(value < 0 for value in values):
                    raise ValueError('阻尼、摩擦、转子惯量不能为负')
                if key == 'rgba' and any(value < 0 or value > 1 for value in values):
                    raise ValueError('RGBA 应在 0 到 1 之间')
                if key in {'range', 'ctrlrange', 'forcerange'} and values[0] >= values[1]:
                    raise ValueError('下限必须小于上限')
                if key in {'contype', 'conaffinity'} and any(value < 0 or int(value) != value for value in values):
                    raise ValueError('碰撞位掩码必须为非负整数')
                target = element
                if kind == 'body' and key in {'mass', 'diaginertia'}:
                    target = element.find('inertial')
                    if target is None:
                        raise ValueError('该连杆没有独立惯性，不能直接修改质量或惯量')
                target.set(key, ' '.join('%.12g' % value for value in values))
                if key in {'range', 'ctrlrange', 'forcerange'}:
                    target.set({'range': 'limited', 'ctrlrange': 'ctrllimited', 'forcerange': 'forcelimited'}[key], 'true')
            with COMPILE_LOCK:
                model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
            self.root = root
            self._commit(model)
            self.dirty = True
            return self.snapshot()

    def save(self, path, overwrite=False):
        with self.lock:
            if self.root is None:
                raise ValueError('请先加载模型')
            target = Path(path).expanduser().resolve()
            if target.suffix.lower() != '.xml':
                raise ValueError('输出文件必须是 .xml')
            if target.exists() and not overwrite:
                raise ValueError('目标已存在，请确认允许覆盖')
            with COMPILE_LOCK:
                mujoco.MjModel.from_xml_string(ET.tostring(self.root, encoding='unicode'))
            target.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary = tempfile.mkstemp(prefix='.workbench-', suffix='.xml', dir=str(target.parent))
            try:
                with os.fdopen(descriptor, 'wb') as output:
                    ET.ElementTree(self.root).write(output, encoding='utf-8', xml_declaration=True)
                os.replace(temporary, str(target))
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
            self.dirty = False
            return {'path': str(target)}


class WorkbenchServer:
    def __init__(self, host='127.0.0.1', port=8775, render=True):
        self.document = ModelDocument()
        self.stop = threading.Event()
        self.thread = None
        self.render_enabled = render
        self.frame = None
        self.render_error = ''
        self.camera_moves = []
        self.pick = None
        self.option_collision = False
        self.quality = 'hd'
        self.frame_condition = threading.Condition()
        self.frame_sequence = 0
        self.render_fps = 0.0
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def reply(self, value, status=200, content_type='application/json'):
                body = value if isinstance(value, bytes) else value.encode() if isinstance(value, str) else json.dumps(value, ensure_ascii=False).encode()
                self.send_response(status)
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self):
                if self.path == '/':
                    self.reply(PAGE, content_type='text/html; charset=utf-8')
                elif self.path == '/api/status':
                    with owner.document.lock:
                        self.reply({'loaded': owner.document.model is not None,
                                    'version': owner.document.version,
                                    'selected_body': owner.document.selected_body,
                                    'render_error': owner.render_error, 'quality': owner.quality,
                                    'fps': round(owner.render_fps, 1)})
                elif self.path == '/api/state':
                    self.reply({**owner.document.snapshot(), 'selected_body': owner.document.selected_body, 'render_error': owner.render_error})
                elif self.path.startswith('/api/stream.mjpg'):
                    self.send_response(200)
                    self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                    self.send_header('Cache-Control', 'no-store')
                    self.end_headers()
                    sequence = -1
                    try:
                        while not owner.stop.is_set():
                            with owner.frame_condition:
                                owner.frame_condition.wait_for(
                                    lambda: owner.frame_sequence != sequence or owner.stop.is_set(), timeout=1.)
                                if owner.stop.is_set():
                                    break
                                sequence, frame = owner.frame_sequence, owner.frame
                            if frame is None:
                                continue
                            self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\n' +
                                             ('Content-Length: %d\r\n\r\n' % len(frame)).encode() + frame + b'\r\n')
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                elif self.path.startswith('/api/frame'):
                    self.reply(owner.frame or b'', status=200 if owner.frame else 204, content_type='image/jpeg')
                else:
                    self.reply({'error': 'not found'}, 404)

            def do_POST(self):
                try:
                    length = int(self.headers.get('Content-Length', '0'))
                    if length > 100000 or length < 0:
                        raise ValueError('invalid request size')
                    payload = json.loads(self.rfile.read(length) or b'{}')
                    if self.path == '/api/load':
                        result = owner.document.load(payload['path'])
                    elif self.path == '/api/edit':
                        result = owner.document.edit(payload['kind'], payload['index'], payload['values'])
                    elif self.path == '/api/pose':
                        result = owner.document.set_pose(payload.get('joint'), payload.get('value'),
                                                         payload.get('reset', False), payload.get('version'))
                    elif self.path == '/api/save':
                        result = owner.document.save(payload['path'], payload.get('overwrite', False))
                    elif self.path == '/api/pick-file':
                        path = _dialog(['--file-selection', '--title=选择机器人 XML 或 URDF',
                                        '--file-filter=Robot models | *.xml *.urdf *.XML *.URDF',
                                        '--file-filter=All files | *'])
                        result = {'path': path}
                    elif self.path == '/api/folder':
                        result = {'path': str(_open_directory(Path(payload['path']).expanduser().resolve().parent))}
                    elif self.path == '/api/view':
                        with owner.document.lock:
                            if 'body' in payload:
                                body = int(payload['body'])
                                if owner.document.model is None or body < -1 or body >= owner.document.model.nbody:
                                    raise ValueError('invalid body')
                                owner.document.selected_body = body
                            if 'collision' in payload:
                                owner.option_collision = bool(payload['collision'])
                            if 'quality' in payload:
                                if payload['quality'] not in RENDER_PRESETS:
                                    raise ValueError('无效画质档位')
                                owner.quality = payload['quality']
                            if 'pick' in payload:
                                coordinates = [float(value) for value in payload['pick']]
                                if len(coordinates) != 2 or not all(0 <= value <= 1 for value in coordinates):
                                    raise ValueError('invalid pick')
                                owner.pick = coordinates
                            if 'action' in payload:
                                action = payload['action']
                                movement = [float(payload.get(key, 0)) for key in ('dx', 'dy')]
                                if action not in {'rotate', 'pan', 'zoom', 'home'} or not all(math.isfinite(value) and abs(value) <= 1 for value in movement):
                                    raise ValueError('invalid camera movement')
                                owner.camera_moves.append((action, *movement))
                        result = {'ok': True}
                    elif self.path == '/api/shutdown':
                        self.reply({'ok': True})
                        threading.Thread(target=owner.close, daemon=True).start()
                        return
                    else:
                        self.reply({'error': 'not found'}, 404)
                        return
                    self.reply(result)
                except Exception as error:
                    self.reply({'error': str(error)}, 400)

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer((host, int(port)), Handler)
        self.server.daemon_threads = True

    @property
    def url(self):
        return 'http://%s:%d/' % self.server.server_address[:2]

    def start(self):
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.render_thread = threading.Thread(target=self._render, daemon=True)
        if self.render_enabled:
            self.render_thread.start()
        return self

    def _render(self):
        renderer = None
        version = -1
        loaded_source = None
        render_quality = None
        fps_started = time.monotonic()
        frames = 0
        try:
            camera = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(camera)
            option = mujoco.MjvOption()
            while not self.stop.is_set():
                started = time.monotonic()
                with self.document.lock:
                    model, data = self.document.model, self.document.data
                    if model is None:
                        self.stop.wait(.05)
                        continue
                    width, height, jpeg_quality, target_fps = RENDER_PRESETS[self.quality]
                    if version != self.document.version or render_quality != self.quality:
                        if renderer is not None:
                            renderer.close()
                        model.vis.global_.offwidth = max(width, model.vis.global_.offwidth)
                        model.vis.global_.offheight = max(height, model.vis.global_.offheight)
                        renderer = mujoco.Renderer(model, height=height, width=width)
                        if loaded_source != self.document.source:
                            camera.lookat[:] = data.xpos[1] if model.nbody > 1 else model.stat.center
                            camera.distance = 2.5 if model.nbody > 1 else max(1., float(model.stat.extent)*1.8)
                            camera.azimuth, camera.elevation = 135, -20
                            loaded_source = self.document.source
                        version = self.document.version
                        render_quality = self.quality
                    for action, horizontal, vertical in self.camera_moves:
                        if action == 'home':
                            body = self.document.selected_body
                            camera.lookat[:] = data.xpos[body] if body > 0 else data.xpos[1] if model.nbody > 1 else model.stat.center
                            camera.distance = 2.5 if model.nbody > 1 else max(1., float(model.stat.extent)*1.8)
                        else:
                            apply_browser_camera_moves(camera, [(action, horizontal, vertical)])
                    self.camera_moves.clear()
                    option.geomgroup[:] = 1
                    if self.option_collision:
                        option.geomgroup[1:] = 0
                    if self.pick is not None:
                        renderer.update_scene(data, camera=camera, scene_option=option)
                        point = np.zeros(3)
                        geom, skin, flex = np.array([-1], dtype=np.int32), np.array([-1], dtype=np.int32), np.array([-1], dtype=np.int32)
                        self.document.selected_body = int(mujoco.mjv_select(model, data, option, width/height, self.pick[0], 1-self.pick[1], renderer.scene, point, geom, flex, skin))
                        self.pick = None
                    renderer.update_scene(data, camera=camera, scene_option=option)
                    for scene_geom in renderer.scene.geoms[:renderer.scene.ngeom]:
                        if (scene_geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and
                                scene_geom.objid >= 0 and
                                model.geom_bodyid[scene_geom.objid] == self.document.selected_body):
                            scene_geom.rgba[:] = [.2, .9, .8, 1.]
                    rgb = renderer.render()
                frame = encode_rgb_jpeg(rgb, quality=jpeg_quality)
                with self.frame_condition:
                    self.frame = frame
                    self.frame_sequence += 1
                    self.frame_condition.notify_all()
                frames += 1
                elapsed = time.monotonic() - fps_started
                if elapsed >= 1.:
                    self.render_fps = frames / elapsed
                    frames, fps_started = 0, time.monotonic()
                self.stop.wait(max(0., 1. / target_fps - (time.monotonic() - started)))
        except Exception as error:
            self.render_error = str(error)
        finally:
            if renderer is not None:
                renderer.close()

    def close(self):
        self.stop.set()
        with self.frame_condition:
            self.frame_condition.notify_all()
        if self.thread is not None:
            self.server.shutdown()
            self.thread.join(timeout=2)
            self.thread = None
        self.server.server_close()
        if getattr(self, 'render_thread', None) and self.render_thread.is_alive():
            self.render_thread.join(timeout=3)


def main(argv=None):
    parser = argparse.ArgumentParser(description='机器人模型工作台')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8775)
    parser.add_argument('--xml', type=Path)
    parser.add_argument('--model', type=Path, help='XML 或 URDF 模型路径')
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args(argv)
    try:
        server = WorkbenchServer(args.host, args.port)
    except OSError as error:
        parser.error('工作台端口 %s:%s 无法使用：%s；可用 --port 更换端口' % (args.host, args.port, error))
    if args.model or args.xml:
        server.document.load(args.model or args.xml)
    server.start()
    print('机器人模型工作台: ' + server.url)
    if not args.no_browser:
        webbrowser.open(server.url)
    try:
        while not server.stop.wait(.5):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
    return 0


PAGE = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>机器人模型工作台</title>
<style>*{box-sizing:border-box}body{margin:0;background:#091321;color:#e5efff;font:14px system-ui}header{padding:16px 22px;border-bottom:1px solid #29405c}h1{font-size:22px;margin:0 0 12px}button,input,select{padding:9px;color:inherit;background:#16283f;border:1px solid #385373;border-radius:6px}button{cursor:pointer}input{min-width:0;width:100%}.files{display:flex;gap:8px}.files input{flex:1}.layout{display:grid;grid-template-columns:260px minmax(300px,1fr) 330px;gap:12px;padding:12px}section{background:#101e30;padding:14px;border-radius:10px;height:calc(100vh - 164px);overflow:auto}h2{font-size:15px;color:#48ddd0}#view{width:100%;aspect-ratio:4/3;background:#030810;object-fit:contain;touch-action:none;cursor:grab}#tree button{display:block;width:100%;text-align:left;margin:4px 0}.active{border-color:#48ddd0;background:#224355}label{display:block;margin:12px 0 5px;color:#adc1da}small{color:#8fa6c3}#status{white-space:pre-wrap;padding:10px;color:#48ddd0}.bad{color:#ff7d8d!important}#stats{line-height:1.8}.tools{display:flex;gap:6px;flex-wrap:wrap;margin:10px 0}#collision,#overwrite{width:auto}.primary{background:#176aa0}#fields input{font-family:monospace}@media(max-width:1000px){.layout{grid-template-columns:1fr}section{height:auto;min-height:200px}}</style>
<header><h1>机器人模型工作台</h1><div class="files"><input id="path" placeholder="机器人 XML 或 URDF 路径"><button id="browse">选择 XML / URDF</button><button id="load" class="primary">加载模型</button><button id="exit">退出</button></div><div id="status" role="status" aria-live="polite">就绪：先选择模型文件，再点击加载。URDF 会自动转换。</div></header>
<div class="layout"><section><h2>模型树</h2><select id="kind"><option value="body">连杆</option><option value="joint">关节</option><option value="geom">几何 / 碰撞体</option><option value="actuator">执行器</option></select><div id="tree"></div><h2>关节姿态滑块</h2><small>拖动预览运动范围，不修改限位、不运行物理仿真。无限位关节使用预览范围；自由 / 球关节暂只读。</small><button id="resetPose">恢复初始姿态</button><div id="jointSliders"></div></section>
<section><h2>三维预览 · 静态检查模式</h2><img id="view"><small>点击选取连杆 · 左键拖动旋转 · 右键拖动平移 · 滚轮缩放</small><div class="tools"><button id="home">重置视角</button><select id="quality" aria-label="预览画质"><option value="smooth">流畅 960×720 / JPEG 88</option><option value="hd" selected>高清 1440×1080 / JPEG 95</option><option value="ultra">超清 1920×1440 / JPEG 97</option></select><span id="renderStats">目标 60 FPS</span><label><input id="collision" type="checkbox"> 仅组 0 几何（常用于碰撞体）</label></div><div id="stats">请选择机器人模型</div></section>
<section><h2 id="selection">对象属性</h2><small>位置单位 m；惯量 kg·m²；关节角度 rad。多个数值用空格分隔。</small><div id="fields"></div><button id="apply" class="primary" style="margin-top:16px">应用并编译验证</button><h2>保存模型</h2><input id="output" placeholder="另存为 XML 路径"><label><input id="overwrite" type="checkbox"> 允许覆盖已有文件</label><div class="tools"><button id="save">另存为</button><button id="folder">打开输出目录</button></div><small>原模型默认不覆盖。保存为展开 include 的 MJCF，资源目录使用绝对路径；不会复制 mesh。重编译会重置到模型初始姿态。</small></section></div>
<script>
const element=id=>document.getElementById(id);let state={loaded:false},selected=null,lastPicked=-1;
const names={pos:'局部位置 XYZ',quat:'旋转四元数 WXYZ',mass:'质量 kg',diaginertia:'主惯量 XYZ',range:'关节范围',damping:'阻尼',frictionloss:'关节摩擦',armature:'转子惯量',size:'几何尺寸（MuJoCo 半尺寸）',rgba:'颜色 RGBA',friction:'滑动 / 扭转 / 滚动摩擦',contype:'碰撞类型位掩码',conaffinity:'碰撞匹配位掩码',ctrlrange:'控制输入范围',forcerange:'执行器力范围',gear:'传动比（6 个数）'};
function message(text,bad=false){element('status').textContent=text;element('status').classList.toggle('bad',bad)}
async function api(path,body){let response=await fetch(path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}),result=await response.json();if(!response.ok)throw Error(result.error);return result}
async function guarded(callback){try{await callback()}catch(error){message(error.message,true)}}
function tree(){element('tree').replaceChildren();if(!state.loaded)return;for(const object of state.objects.filter(object=>object.kind===element('kind').value)){const button=document.createElement('button');let depth=0,parent=object.parent;while(parent>0&&depth<30){depth++;const ancestor=state.objects.find(item=>item.kind==='body'&&item.id===parent);parent=ancestor?ancestor.parent:0}button.style.paddingLeft=(10+depth*12)+'px';button.textContent=object.name+' ['+object.type+']';button.classList.toggle('active',selected?.kind===object.kind&&selected?.index===object.index);button.onclick=()=>choose(object);element('tree').append(button)}}
function choose(object){selected=object;lastPicked=object.body;element('selection').textContent=object.name;element('fields').replaceChildren();for(const key of object.editable){const label=document.createElement('label'),input=document.createElement('input');label.textContent=names[key]||key;input.dataset.field=key;input.value=object.values[key].join(' ');element('fields').append(label,input)}tree();guarded(()=>api('/api/view',{body:object.body}))}
let posePending=new Map(),poseSending=false;
async function flushPose(){if(poseSending)return;poseSending=true;try{while(posePending.size){const [joint,payload]=posePending.entries().next().value;posePending.delete(joint);await api('/api/pose',payload)}}catch(error){posePending.clear();message(error.message,true)}finally{poseSending=false}}
function buildJointSliders(){element('jointSliders').replaceChildren();for(const object of state.objects.filter(item=>item.kind==='joint')){const label=document.createElement('label');label.textContent=object.name;element('jointSliders').append(label);if(!object.pose){const note=document.createElement('small');note.textContent='自由 / 球关节：只读';element('jointSliders').append(note);continue}const pose=object.pose,output=document.createElement('output'),slider=document.createElement('input'),limits=document.createElement('small');slider.type='range';slider.min=pose.minimum;slider.max=pose.maximum;slider.step=(pose.maximum-pose.minimum)/1000||.001;slider.value=pose.value;slider.setAttribute('aria-label',object.name+' 姿态');const format=value=>Number(value).toFixed(3)+' '+pose.unit+(pose.unit==='rad'?' / '+(Number(value)*180/Math.PI).toFixed(1)+'°':'');output.textContent=format(pose.value);limits.textContent=format(pose.minimum)+' ↔ '+format(pose.maximum)+(pose.limited?'':'（预览范围，非限位）');slider.oninput=()=>{output.textContent=format(slider.value);posePending.set(object.id,{joint:object.id,value:Number(slider.value),version:state.version});flushPose()};element('jointSliders').append(output,slider,limits)}}
element('resetPose').onclick=()=>guarded(async()=>{posePending.clear();await api('/api/pose',{reset:true,version:state.version});adopt(await api('/api/state'));message('已恢复初始姿态；模型参数未改变')});
function adopt(result){state=result;posePending.clear();tree();if(state.loaded)buildJointSliders();element('stats').textContent=state.loaded?`连杆 ${state.stats.bodies} · 关节 ${state.stats.joints} · 几何 ${state.stats.geoms} · 执行器 ${state.stats.actuators} · 总质量 ${state.stats.mass.toFixed(3)} kg`:''}
element('kind').onchange=tree;element('browse').onclick=()=>guarded(async()=>{const result=await api('/api/pick-file',{});if(result.path)element('path').value=result.path});
element('load').onclick=async()=>{if(state.dirty&&!confirm('当前有未保存修改，仍要加载其他模型？'))return;const path=element('path').value.trim();if(!path){message('请先点击“选择 XML / URDF”选择文件，或输入完整文件路径。',true);alert('尚未选择模型文件');return}const button=element('load');button.disabled=true;button.textContent='加载中…';element('browse').disabled=true;message('正在加载 '+path+'；URDF 会先转换，复杂模型可能需要一些时间…');try{const loaded=await api('/api/load',{path});selected=null;lastPicked=-1;adopt(loaded);element('fields').replaceChildren();element('selection').textContent='对象属性';element('output').value=state.source.replace(/\.(xml|urdf)$/i,'_edited.xml');message(state.converted_path?'URDF 已转换并加载：'+state.converted_path:'模型已加载，点击模型树或画面选择连杆')}catch(error){message('模型加载失败：'+error.message,true);alert('模型加载失败：\n'+error.message)}finally{button.disabled=false;button.textContent='加载模型';element('browse').disabled=false}};
element('apply').onclick=()=>guarded(async()=>{if(!selected)throw Error('请先选择对象');const values={};element('fields').querySelectorAll('input').forEach(input=>{const parsed=input.value.trim().split(/[\s,]+/).map(Number);if(!input.value.trim()||!parsed.every(Number.isFinite))throw Error('无效数值');if(parsed.join(' ')!==selected.values[input.dataset.field].join(' '))values[input.dataset.field]=parsed});if(!Object.keys(values).length){message('没有属性变化');return}const kind=selected.kind,index=selected.index;adopt(await api('/api/edit',{kind,index,values}));choose(state.objects.find(object=>object.kind===kind&&object.index===index));message('修改已通过 MuJoCo 编译验证；请另存为保存')});
element('save').onclick=()=>guarded(async()=>{const overwrite=element('overwrite').checked;if(overwrite&&!confirm('确认允许覆盖目标文件？'))return;const result=await api('/api/save',{path:element('output').value,overwrite});state.dirty=false;message('已保存：'+result.path)});element('folder').onclick=()=>guarded(()=>api('/api/folder',{path:element('output').value}));element('home').onclick=()=>guarded(()=>api('/api/view',{action:'home'}));element('collision').onchange=()=>guarded(()=>api('/api/view',{collision:element('collision').checked}));
const view=element('view');let drag=null;view.oncontextmenu=event=>event.preventDefault();view.ondragstart=()=>false;view.onpointerdown=event=>{if(![0,2].includes(event.button))return;view.setPointerCapture(event.pointerId);drag={x:event.clientX,y:event.clientY,startX:event.clientX,startY:event.clientY,button:event.button,moved:false}};view.onpointermove=event=>{if(!drag)return;const dx=(event.clientX-drag.x)/view.clientWidth,dy=(event.clientY-drag.y)/view.clientHeight;if(Math.hypot(event.clientX-drag.startX,event.clientY-drag.startY)>4)drag.moved=true;drag.x=event.clientX;drag.y=event.clientY;if(drag.moved)guarded(()=>api('/api/view',{action:drag.button===0?'rotate':'pan',dx,dy}))};view.onpointerup=event=>{if(drag&&!drag.moved&&drag.button===0){const bounds=view.getBoundingClientRect();guarded(()=>api('/api/view',{pick:[(event.clientX-bounds.left)/bounds.width,(event.clientY-bounds.top)/bounds.height]}))}drag=null};view.onpointercancel=()=>drag=null;view.addEventListener('wheel',event=>{event.preventDefault();guarded(()=>api('/api/view',{action:'zoom',dy:Math.sign(event.deltaY)*.1}))},{passive:false});
function connectStream(){view.src='/api/stream.mjpg?t='+Date.now()}view.onerror=()=>setTimeout(connectStream,1000);connectStream();element('quality').onchange=()=>guarded(()=>api('/api/view',{quality:element('quality').value}));
let statusBusy=false;setInterval(async()=>{if(statusBusy)return;statusBusy=true;try{const result=await api('/api/status');element('quality').value=result.quality;element('renderStats').textContent='实际渲染 '+result.fps+' FPS / 目标 60 FPS';if(!state.loaded&&result.loaded){adopt(await api('/api/state'));element('path').value=state.source;element('output').value=state.source.replace(/\.(xml|urdf)$/i,'_edited.xml')}if(result.render_error)message('渲染失败：'+result.render_error+'；可使用 MUJOCO_GL=egl 重新启动',true);if(result.selected_body!==lastPicked){lastPicked=result.selected_body;const object=state.objects?.find(object=>object.kind==='body'&&object.id===lastPicked);if(object){element('kind').value='body';choose(object)}}}catch(error){message(error.message,true)}finally{statusBusy=false}},600);
element('exit').onclick=()=>guarded(async()=>{if(!confirm('退出工作台？未保存修改会丢失。'))return;await api('/api/shutdown',{});document.body.textContent='模型工作台已退出，可以关闭页面。'});addEventListener('beforeunload',event=>{if(state.dirty){event.preventDefault();event.returnValue=''}});
</script></html>'''


if __name__ == '__main__':
    raise SystemExit(main())
