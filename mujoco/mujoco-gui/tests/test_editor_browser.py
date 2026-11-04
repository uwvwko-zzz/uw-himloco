from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import shutil
import subprocess
import tempfile
import threading
import unittest

from runtime_control.scene_editor import build_scene_editor_html


class EditorBrowserTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('google-chrome'), 'Chrome is not installed')
    def test_multi_selection_copy_alignment_snap_and_delete(self):
        checks = r'''
try {
    function check(condition,message){if(!condition)throw Error(message)}
    byId('spawnAuto').checked=false;
    scene.obstacles=[
        {kind:'platform',x:.13,y:.18,z:0,yaw:0,name:'block',params:{length:1,width:1,height:.3}},
        {kind:'platform',x:2.31,y:1.17,z:0,yaw:0,name:'second',params:{length:2,width:1,height:.3}}
    ];
    select(0);
    list.querySelector('[data-i="1"]').onclick({shiftKey:true});
    check(selectedObstacles.size===2,'multi selection');
    byId('duplicateObstacles').click();
    check(scene.obstacles.length===4&&selectedObstacles.size===2,'copy count');
    check(scene.obstacles[2].name==='block_copy','copy unique name');
    scene.obstacles[2].params.height=2;
    check(scene.obstacles[0].params.height===.3,'deep copy');
    byId('alignment').value='left';byId('alignObstacles').click();
    check(Math.abs(obstacleBounds(scene.obstacles[2]).left-obstacleBounds(scene.obstacles[3]).left)<1e-9,'edge alignment');
    byId('gridSpacing').value='.25';byId('snapObstacles').click();
    check([...selectedObstacles].every(index=>Math.abs(scene.obstacles[index].x/.25-Math.round(scene.obstacles[index].x/.25))<1e-9),'snap');
    byId('deleteObstacles').click();
    check(scene.obstacles.length===2&&selectedObstacles.size===0,'batch delete');
    byId('selectAllObstacles').click();
    const anchor=worldToView(scene.obstacles[0].x,scene.obstacles[0].y),bounds=canvas.getBoundingClientRect();
    const event={button:0,clientX:bounds.left+anchor[0]*bounds.width/canvas.width,clientY:bounds.top+anchor[1]*bounds.height/canvas.height};
    canvas.onmousedown(event);canvas.onmousemove({...event,clientX:event.clientX+30});onmouseup();
    check(Math.abs((scene.obstacles[1].x-scene.obstacles[0].x)-(2.31-.13))<1e-9,'group spacing');
    select(-1);check(selectedObstacles.size===0,'selection clear');
    document.body.setAttribute('data-editor-test','passed');
} catch(error){document.body.setAttribute('data-editor-test','FAILED: '+error.message)}
'''
        page = build_scene_editor_html().replace('</script>', checks + '</script>')

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                content = page.encode() if self.path == '/' else b'{"scenes":[]}'
                self.send_response(200)
                self.end_headers()
                self.wfile.write(content)

            def do_POST(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"height":0,"position":[0,0,0.45],"warnings":[]}')

            def log_message(self, *_):
                pass

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory(prefix='editor-browser-test-') as profile:
                result = subprocess.run([
                    shutil.which('google-chrome'), '--headless', '--no-sandbox',
                    '--disable-gpu', '--disable-dev-shm-usage', '--no-first-run',
                    '--user-data-dir=' + profile, '--dump-dom', '--timeout=10000',
                    'http://127.0.0.1:%d/' % server.server_port,
                ], capture_output=True, text=True, timeout=25)
            self.assertIn('data-editor-test="passed"', result.stdout, result.stdout[-3000:] + result.stderr[-1000:])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
