"""RT-DETRv2 checkpoint → ONNX。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union


def load_export_state(checkpoint: Dict[str, Any]) -> Dict[str, Any]:
    ema = checkpoint.get("ema")
    if isinstance(ema, dict) and ema.get("module") is not None:
        return ema["module"]
    if "model" in checkpoint:
        return checkpoint["model"]
    return checkpoint


def _load_model_for_export(cfg, checkpoint: Optional[Union[str, Path]]):
    import torch

    from src.misc.dist_utils import de_parallel

    model = de_parallel(cfg.model).cpu()
    if checkpoint:
        payload = torch.load(str(checkpoint), map_location="cpu")
        state = load_export_state(payload)
        # imgsz 与训练不同时 decoder.anchors / valid_mask 形状会变；
        # 与 solver tuning 加载一致：按当前 eval_spatial_size 已生成的 buffer 保留。
        model_sd = model.state_dict()
        filtered = {}
        skipped = []
        for key, value in state.items():
            if key not in model_sd:
                skipped.append(key)
                continue
            if tuple(value.shape) != tuple(model_sd[key].shape):
                skipped.append(key)
                continue
            filtered[key] = value
        missing, unexpected = model.load_state_dict(filtered, strict=False)
        if skipped:
            print(
                "export load: skipped shape/key mismatch "
                f"(anchors/class_head/imgsz): {skipped[:12]}"
                + (" ..." if len(skipped) > 12 else "")
            )
        if missing:
            print(f"export load: missing keys sample: {list(missing)[:8]}")
        if unexpected:
            print(f"export load: unexpected keys sample: {list(unexpected)[:8]}")
    return model.deploy()


def export_to_onnx(
    cfg,
    output_file: Union[str, Path],
    input_size: int,
    *,
    checkpoint: Optional[Union[str, Path]] = None,
    check: bool = True,
    simplify: bool = False,
    opset_version: int = 16,
) -> Path:
    """将 cfg.model 导出为 ONNX。有 checkpoint 时先加载（优先 EMA）。

    导出用 batch=1；虽写了 ``dynamic_axes``，HybridEncoder 内
    ``nn.MultiheadAttention`` 仍会把部分 Reshape 写成 batch=1 常量。
    推理 / ``test_core`` 评估必须 batch=1，否则 ORT 报 node_view Reshape 失败。
    """
    import torch
    import torch.nn as nn

    class _DeployModel(nn.Module):
        def __init__(self, model: nn.Module, postprocessor: nn.Module) -> None:
            super().__init__()
            self.model = model
            self.postprocessor = postprocessor

        def forward(self, images, orig_target_sizes):
            outputs = self.model(images)
            outputs = self.postprocessor(outputs, orig_target_sizes)
            return outputs

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = _load_model_for_export(cfg, checkpoint)

    post = cfg.postprocessor
    if hasattr(post, "cpu"):
        post = post.cpu()
    post = post.deploy()

    wrapped = _DeployModel(model, post).eval()
    size_i = int(input_size)
    # 必须与推理侧一致：batch=1。勿改为 >1 再声明 dynamic——MHA 仍会写死该 batch。
    data = torch.rand(1, 3, size_i, size_i)
    size = torch.tensor([[size_i, size_i]])
    _ = wrapped(data, size)

    export_kw = dict(
        input_names=["images", "orig_target_sizes"],
        output_names=["labels", "boxes", "scores"],
        dynamic_axes={
            "images": {0: "N"},
            "orig_target_sizes": {0: "N"},
        },
        opset_version=int(opset_version),
        verbose=False,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(
            wrapped, (data, size), str(out_path), dynamo=False, **export_kw
        )
    except TypeError:
        torch.onnx.export(wrapped, (data, size), str(out_path), **export_kw)

    if check:
        import onnx

        onnx.checker.check_model(onnx.load(str(out_path)))
        print("Check export onnx model done...")

    if simplify:
        import onnx
        import onnxsim

        input_shapes = {"images": data.shape, "orig_target_sizes": size.shape}
        simplified, ok = onnxsim.simplify(
            str(out_path),
            input_shapes=input_shapes,
            dynamic_input_shape=True,
        )
        onnx.save(simplified, str(out_path))
        print(f"Simplify onnx model {ok}...")

    return out_path


def export_to_onnx_rknn(
    cfg,
    output_file: Union[str, Path],
    input_size: int,
    *,
    checkpoint: Optional[Union[str, Path]] = None,
    check: bool = True,
    simplify: bool = False,
    opset_version: int = 16,
) -> Path:
    """导出 RKNN 友好 ONNX：单输入 ``images``，输出 logits/boxes，无图内 TopK。

    后处理（sigmoid / TopK / 框缩放到原图）放在 CPU，见
    ``scanly/train/tools/convert_rtdetr_rknn.py``。

    导出时启用 ``RTDETR_RKNN_BILINEAR_SAMPLE=1``，用 Gather 双线性替代
    ``GridSample``（toolkit2 2.3.2 板上 runtime 不支持该算子）。
    """
    import os

    import torch
    import torch.nn as nn

    class _RknnModel(nn.Module):
        def __init__(self, model: nn.Module) -> None:
            super().__init__()
            self.model = model

        def forward(self, images):
            outputs = self.model(images)
            return outputs["pred_logits"], outputs["pred_boxes"]

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prev_flag = os.environ.get("RTDETR_RKNN_BILINEAR_SAMPLE")
    os.environ["RTDETR_RKNN_BILINEAR_SAMPLE"] = "1"
    try:
        model = _load_model_for_export(cfg, checkpoint)
        wrapped = _RknnModel(model).eval()
        size_i = int(input_size)
        data = torch.rand(1, 3, size_i, size_i)
        _ = wrapped(data)

        export_kw = dict(
            input_names=["images"],
            output_names=["pred_logits", "pred_boxes"],
            opset_version=int(opset_version),
            verbose=False,
            do_constant_folding=True,
        )
        try:
            torch.onnx.export(
                wrapped, data, str(out_path), dynamo=False, **export_kw
            )
        except TypeError:
            torch.onnx.export(wrapped, data, str(out_path), **export_kw)

        if check:
            import onnx

            m = onnx.load(str(out_path))
            onnx.checker.check_model(m)
            grid_ops = [n.op_type for n in m.graph.node if n.op_type == "GridSample"]
            if grid_ops:
                raise RuntimeError(
                    "RKNN 友好 ONNX 仍含 GridSample，请检查 "
                    "RTDETR_RKNN_BILINEAR_SAMPLE 是否生效"
                )
            print("Check export rknn-friendly onnx model done (no GridSample)...")

        if simplify:
            import onnx
            import onnxsim

            simplified, ok = onnxsim.simplify(
                str(out_path),
                input_shapes={"images": list(data.shape)},
                dynamic_input_shape=False,
            )
            onnx.save(simplified, str(out_path))
            print(f"Simplify rknn-friendly onnx model {ok}...")

        return out_path
    finally:
        if prev_flag is None:
            os.environ.pop("RTDETR_RKNN_BILINEAR_SAMPLE", None)
        else:
            os.environ["RTDETR_RKNN_BILINEAR_SAMPLE"] = prev_flag
