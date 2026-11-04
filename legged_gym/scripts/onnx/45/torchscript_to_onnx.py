# 文件：onnx/pt_to_onnx.py

import argparse
from pathlib import Path

import torch
import onnx

def export(policy_path):
    policy_path = Path(policy_path).expanduser().resolve()
    if not policy_path.is_file():
        raise FileNotFoundError(f"找不到模型: {policy_path}")
    output_path = policy_path.with_suffix(".onnx")
    
    print(f"[INFO] 从 TorchScript 导出 ONNX")
    print(f"[INFO] 输入：{policy_path}")
    print(f"[INFO] 输出：{output_path}")
    
    # === 1. 加载 TorchScript 模型 ===
    scripted_model = torch.jit.load(str(policy_path), map_location='cpu')
    scripted_model.eval()
    
    print(f"[INFO] ✅ TorchScript 加载成功")
    print(f"[INFO]    参数量：{sum(p.numel() for p in scripted_model.parameters()):,}")
    
    # === 2. 测试推理 ===
    dummy_input = torch.randn(1, 270)
    with torch.no_grad():
        test_output = scripted_model(dummy_input)
    print(f"[INFO]    输入形状：{dummy_input.shape}")
    print(f"[INFO]    输出形状：{test_output.shape}")
    
    # === 3. 导出 ONNX ===
    print(f"[INFO] 导出 ONNX...")
    
    torch.onnx.export(
        scripted_model,          # ← 直接用 TorchScript 模型
        dummy_input,
        str(output_path),
        input_names=['obs_history'],
        output_names=['actions'],
        dynamic_axes={
            'obs_history': {0: 'batch_size'},
            'actions': {0: 'batch_size'}
        },
        opset_version=12,
        do_constant_folding=True,
        verbose=False
    )
    
    print(f"[INFO] ✅ ONNX 导出成功")
    
    # === 4. 验证 ONNX ===
    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    print(f"[INFO] ✅ ONNX 验证通过")
    
    # === 5. 测试 ONNX 推理 ===
    import onnxruntime as ort
    session = ort.InferenceSession(str(output_path))
    ort_output = session.run(None, {'obs_history': dummy_input.numpy()})
    print(f"[INFO] ✅ ONNX 推理测试成功")
    print(f"[INFO]    ONNX 输出形状：{ort_output[0].shape}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    export(parser.parse_args().model)
