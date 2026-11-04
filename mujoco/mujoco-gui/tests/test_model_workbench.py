import json
from pathlib import Path
import tempfile
import unittest
from urllib.request import Request, urlopen

import mujoco

from runtime_control.model_workbench import ModelDocument, WorkbenchServer
from runtime_control.scene_editor import DEFAULT_DOG_XML


class ModelWorkbenchTests(unittest.TestCase):
    def test_joint_pose_slider_limits_and_reset(self):
        document = ModelDocument()
        state = document.load(DEFAULT_DOG_XML)
        joint = next(item for item in state['objects'] if item['kind'] == 'joint' and item['pose'] and item['pose']['limited'])
        address = document.model.jnt_qposadr[joint['id']]
        document.set_pose(joint['id'], joint['pose']['maximum'] + 5, version=state['version'])
        self.assertAlmostEqual(document.data.qpos[address], joint['pose']['maximum'])
        self.assertFalse(document.dirty)
        document.set_pose(reset=True)
        self.assertAlmostEqual(document.data.qpos[address], document.model.qpos0[address])
        with self.assertRaises(ValueError):
            document.set_pose(joint['id'], float('nan'))
        with self.assertRaises(ValueError):
            document.set_pose(joint['id'], 0, version=-1)

    def test_urdf_import_edit_and_export_without_touching_source(self):
        source = Path(__file__).resolve().parents[1] / 'eg/dog/urdf/dog.urdf'
        original = source.read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            document = ModelDocument(import_dir=Path(directory) / 'imports')
            state = document.load(source)
            self.assertEqual(state['source'], str(source))
            self.assertEqual(state['stats']['actuators'], 12)
            self.assertTrue(Path(state['converted_path']).is_file())
            document.edit('body', 0, {'mass': [6.]})
            output = Path(directory) / 'export' / 'dog_edited.xml'
            document.save(output)
            model = mujoco.MjModel.from_xml_path(str(output))
            self.assertAlmostEqual(model.body_mass[1], 6.)
            version = document.version
            with self.assertRaises(ValueError):
                document.load(Path(directory) / 'missing.urdf')
            self.assertEqual(document.version, version)
        self.assertEqual(original, source.read_bytes())

    def test_dog_edit_validate_save_and_reopen(self):
        document = ModelDocument()
        original = DEFAULT_DOG_XML.read_bytes()
        state = document.load(DEFAULT_DOG_XML)
        self.assertEqual(state['stats']['actuators'], 12)
        body = next(item for item in state['objects'] if item['kind'] == 'body')
        changed = document.edit('body', body['index'], {'mass': [5.2]})
        self.assertTrue(changed['dirty'])
        self.assertAlmostEqual(document.model.body_mass[body['id']], 5.2)
        version = document.version
        with self.assertRaises(ValueError):
            document.edit('body', body['index'], {'mass': [-1]})
        self.assertEqual(document.version, version)
        with self.assertRaises(ValueError):
            document.edit('geom', 0, {'unknown': [1]})
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'different_folder' / 'dog.xml'
            document.save(target)
            reopened = mujoco.MjModel.from_xml_path(str(target))
            self.assertAlmostEqual(reopened.body_mass[body['id']], 5.2)
            with self.assertRaises(ValueError):
                document.save(target)
            document.save(target, overwrite=True)
        self.assertEqual(DEFAULT_DOG_XML.read_bytes(), original)

    def test_joint_actuator_geometry_and_transactional_compile(self):
        document = ModelDocument()
        state = document.load(DEFAULT_DOG_XML)
        joint = next(item for item in state['objects'] if item['kind'] == 'joint' and item['editable'])
        document.edit('joint', joint['index'], {'damping': [.8], 'range': [-1., 1.]})
        self.assertAlmostEqual(document.model.dof_damping[document.model.jnt_dofadr[joint['id']]], .8)
        document.edit('actuator', 0, {'ctrlrange': [-30, 30]})
        self.assertEqual(document.model.actuator_ctrlrange[0].tolist(), [-30, 30])
        geom = next(item for item in state['objects'] if item['kind'] == 'geom' and item['type'] == 'box')
        document.edit('geom', geom['index'], {'rgba': [.2, .4, .6, 1]})
        version = document.version
        with self.assertRaises(ValueError):
            document.edit('geom', geom['index'], {'size': [-1, -1, -1]})
        self.assertEqual(document.version, version)

    def test_http_load_edit_save(self):
        server = WorkbenchServer(port=0, render=False).start()
        def post(path, body):
            request = Request(server.url + path, data=json.dumps(body).encode(),
                              headers={'Content-Type': 'application/json'}, method='POST')
            return json.loads(urlopen(request, timeout=5).read())
        try:
            state = post('api/load', {'path': str(DEFAULT_DOG_XML)})
            self.assertTrue(state['loaded'])
            post('api/edit', {'kind': 'body', 'index': 0, 'values': {'mass': [5]}})
            with tempfile.TemporaryDirectory() as directory:
                result = post('api/save', {'path': str(Path(directory) / 'saved.xml')})
                self.assertTrue(Path(result['path']).is_file())
            self.assertIn('机器人模型工作台', urlopen(server.url).read().decode())
            status = json.loads(urlopen(server.url + 'api/status').read())
            self.assertTrue(status['loaded'])
            self.assertEqual(status['quality'], 'hd')
            post('api/view', {'quality': 'ultra'})
            self.assertEqual(server.quality, 'ultra')
            with server.frame_condition:
                server.frame = b'test-jpeg'
                server.frame_sequence += 1
                server.frame_condition.notify_all()
            with urlopen(server.url + 'api/stream.mjpg', timeout=3) as stream:
                self.assertIn('multipart/x-mixed-replace', stream.headers['Content-Type'])
                self.assertEqual(stream.readline(), b'--frame\r\n')
                self.assertEqual(stream.readline(), b'Content-Type: image/jpeg\r\n')
                self.assertEqual(stream.readline(), b'Content-Length: 9\r\n')
                self.assertEqual(stream.readline(), b'\r\n')
                self.assertEqual(stream.read(9), b'test-jpeg')
        finally:
            server.close()
