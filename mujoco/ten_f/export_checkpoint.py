"""Export any compatible 10f checkpoint without replacing the v1 artifacts."""
import argparse
import json
from pathlib import Path
import torch
import numpy as np
import onnx
import onnxruntime as ort
from prepare import InferencePolicy


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    state = checkpoint['model_state_dict']
    runtime_control = (checkpoint.get('infos') or {}).get('runtime_control')
    sidecar = args.output.parent/'config.json'
    if runtime_control is not None and sidecar.is_file():
        deployment = json.loads(sidecar.read_text())
        for key, values in [('kp', runtime_control['kp_per_joint']),
                            ('kd', runtime_control['kd_per_joint'])]:
            np.testing.assert_allclose(values, deployment[key], atol=1e-6, rtol=0,
                                       err_msg='Deployment '+key+' differs from saved training gains')
    policy = InferencePolicy().eval()
    policy.load_state_dict({('encoder.'+k[len('estimator.encoder.'):] if k.startswith('estimator.encoder.') else k):v
                            for k,v in state.items() if k.startswith(('actor.','estimator.encoder.'))})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scripted = torch.jit.script(policy)
    torch.manual_seed(1)
    samples = torch.randn(128,276)
    with torch.inference_mode():
        error = float((scripted(samples)-policy(samples)).abs().max())
    if error > 1e-6:
        raise RuntimeError('TorchScript export mismatch')
    pt_path = args.output.with_suffix('.pt')
    onnx_path = args.output.with_suffix('.onnx')
    scripted.save(str(pt_path))
    torch.onnx.export(policy, samples[:1], str(onnx_path), opset_version=13,
                      input_names=['history'], output_names=['actions'],
                      dynamic_axes={'history':{0:'batch'},'actions':{0:'batch'}})
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=options,
                                   providers=['CPUExecutionProvider'])
    onnx_error = 0.
    cases = {}
    single_cases = {}
    for name,values,atol in [('zeros',torch.zeros(1,276),1e-5),
                              ('normal',samples,3e-5),
                              ('small',samples*0.01,1e-5),
                              ('large',samples*10,1e-4)]:
        with torch.inference_mode():
            reference = policy(values).numpy()
        actual = session.run(['actions'], {'history':values.numpy()})[0]
        # FP32 matrix-reduction order differs between eager and ONNX Runtime.
        # Normal inputs allow 3e-5 action error (7.5e-6 rad at scale .25).
        # Also test batch=1, the actual deployment path, below.
        np.testing.assert_allclose(actual, reference, atol=atol, rtol=1e-5)
        case_error = float(np.abs(actual-reference).max())
        cases[name] = {'max_error':case_error,'atol':atol,'rtol':1e-5}
        onnx_error = max(onnx_error,case_error)
        with torch.inference_mode():
            single_reference = np.concatenate([policy(row[None]).numpy() for row in values])
        single_actual = np.concatenate([session.run(['actions'], {'history':row[None].numpy()})[0] for row in values])
        np.testing.assert_allclose(single_actual, single_reference, atol=atol, rtol=1e-5)
        single_error = float(np.abs(single_actual-single_reference).max())
        # Absolute ceiling prevents relative tolerance from hiding large errors.
        if max(case_error, single_error) > 1e-4:
            raise RuntimeError('ONNX absolute error exceeds 1e-4 action units')
        single_cases[name] = {'max_error':single_error, 'atol':atol, 'rtol':1e-5}
        onnx_error = max(onnx_error, single_error)
    report = {'checkpoint':str(args.checkpoint),'policy':str(pt_path),
              'onnx_policy':str(onnx_path),'input':'history[batch,276]',
              'output':'actions[batch,12]','torchscript_max_error':error,
              'onnx_max_error':onnx_error,'onnx_checks':cases,'single_observation_checks':single_cases,'absolute_error_ceiling':1e-4,'opset':13,
              'runtime_control_from_checkpoint':runtime_control}
    onnx_path.with_suffix('.export.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
