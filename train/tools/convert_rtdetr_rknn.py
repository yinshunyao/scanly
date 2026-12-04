#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""RT-DETRv2 .pth → RKNN 友好 ONNX → rk3588 .rknn，并可选冒烟推理。

支持 INT8 训练后量化（PTQ）：从 VOC 训练集抽样校准图，写 dataset.txt 后
``rknn.build(do_quantization=True)``。参数只改文件末尾 ``__main__`` 变量。
远端转换口令用环境变量 ``RK3588_SSH_PASS``，勿把口令写进本文件。

说明见同目录 ``RT-DETRv2-RKNN-INT8量化说明.md``。
"""
from __future__ import annotations

import logging
import os
import random
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)

_TOOLS_DIR = Path(__file__).resolve().parent
_TRAIN_DIR = _TOOLS_DIR.parent
_DETECT_CORE_ROOT = _TRAIN_DIR / "detect_core"
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _setup_detect_core_path() -> None:
    if str(_DETECT_CORE_ROOT) not in sys.path:
        sys.path.insert(0, str(_DETECT_CORE_ROOT))
    if str(_TRAIN_DIR) not in sys.path:
        sys.path.insert(0, str(_TRAIN_DIR))


def resolve_path(raw: str | Path, *, base: Path) -> Path:
    path = Path(str(raw).strip()).expanduser()
    if not path.is_absolute():
        path = (base / path).resolve()
    return path


def export_rknn_onnx(
    *,
    checkpoint: Path,
    model_yml: Path,
    output_onnx: Path,
    imgsz: int,
    num_classes: int,
    check: bool = True,
    simplify: bool = False,
) -> Path:
    """本机用 detect_core 导出单输入友好 ONNX。"""
    import os as _os

    _setup_detect_core_path()
    prev = Path.cwd()
    _os.chdir(_DETECT_CORE_ROOT)
    try:
        from src.core import YAMLConfig
        from src.misc.onnx_export import export_to_onnx_rknn

        update: dict[str, Any] = {
            "num_classes": int(num_classes),
            "remap_mscoco_category": False,
            "eval_spatial_size": [int(imgsz), int(imgsz)],
            "PResNet": {"pretrained": False},
            "tuning": None,
        }
        logger.info(
            "导出 RKNN 友好 ONNX: ckpt=%s out=%s imgsz=%d nc=%d",
            checkpoint,
            output_onnx,
            imgsz,
            num_classes,
        )
        ycfg = YAMLConfig(str(model_yml), **update)
        _ = ycfg.model
        path = export_to_onnx_rknn(
            ycfg,
            output_onnx,
            imgsz,
            checkpoint=checkpoint,
            check=check,
            simplify=simplify,
        )
        logger.info("友好 ONNX 已写出: %s", path)
        return Path(path)
    finally:
        _os.chdir(prev)


def list_voc_jpeg_images(jpeg_dir: Path) -> list[Path]:
    if not jpeg_dir.is_dir():
        raise FileNotFoundError(f"JPEGImages 目录不存在: {jpeg_dir}")
    return sorted(
        p
        for p in jpeg_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in _IMAGE_EXTS
        and not p.name.startswith("._")
    )


def _voc_object_names(xml_path: Path) -> set[str]:
    try:
        root = ET.parse(xml_path).getroot()
    except Exception:
        return set()
    names: set[str] = set()
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        if name:
            names.add(name)
    return names


def sample_calib_images_from_voc(
    voc_split_dir: Path,
    *,
    n: int = 100,
    seed: int = 42,
    prefer_class_names: Sequence[str] | None = None,
) -> list[Path]:
    """从 VOC 某一 split（含 JPEGImages/Annotations）抽样校准图。

    优先抽「标注里含 prefer 类」的图，不足再补其它图；固定 seed 可复现。
    """
    jpeg_dir = voc_split_dir / "JPEGImages"
    ann_dir = voc_split_dir / "Annotations"
    images = list_voc_jpeg_images(jpeg_dir)
    if not images:
        raise FileNotFoundError(f"无可用图片: {jpeg_dir}")
    n = max(1, min(int(n), len(images)))
    prefer = {str(x).strip() for x in (prefer_class_names or []) if str(x).strip()}

    preferred: list[Path] = []
    others: list[Path] = []
    for img in images:
        xml_path = ann_dir / f"{img.stem}.xml"
        names = _voc_object_names(xml_path) if xml_path.is_file() else set()
        if prefer and names.intersection(prefer):
            preferred.append(img)
        else:
            others.append(img)

    rng = random.Random(int(seed))
    rng.shuffle(preferred)
    rng.shuffle(others)
    picked = (preferred + others)[:n]
    logger.info(
        "校准抽样: voc=%s n=%d/%d prefer=%s hit_prefer=%d seed=%d",
        voc_split_dir,
        len(picked),
        len(images),
        sorted(prefer) if prefer else [],
        sum(1 for p in picked if p in preferred),
        seed,
    )
    return picked


def prepare_calib_dataset(
    *,
    voc_split_dir: Path,
    out_calib_dir: Path,
    imgsz: int,
    n: int = 100,
    seed: int = 42,
    prefer_class_names: Sequence[str] | None = None,
) -> Path:
    """抽样并写出与推理一致的 RGB 拉伸图 + ``dataset.txt``（供 toolkit2 量化）。

    返回 dataset.txt 路径。图片为 ``imgsz x imgsz`` RGB JPEG，与板上
    ``RtdetrRknnSession`` 预处理一致。
    """
    import cv2

    picked = sample_calib_images_from_voc(
        voc_split_dir,
        n=n,
        seed=seed,
        prefer_class_names=prefer_class_names,
    )
    img_out = out_calib_dir / "images"
    if img_out.is_dir():
        shutil.rmtree(img_out)
    img_out.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    side = max(1, int(imgsz))
    for i, src in enumerate(picked):
        bgr = cv2.imread(str(src))
        if bgr is None:
            logger.warning("跳过无法读取: %s", src)
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != side or rgb.shape[1] != side:
            rgb = cv2.resize(rgb, (side, side), interpolation=cv2.INTER_LINEAR)
        # 存 RGB：OpenCV 写盘按 BGR 通道序，故先转回「文件内通道=RGB」用 PIL 更稳
        # RGB uint8 .npy，布局 NCHW (1,3,H,W)：toolkit2 对 .npy 要求 nchw；
        # 比 JPEG+OpenCV 更不容易拧通道。文件名禁用空格。
        out_path = img_out / f"{i:04d}.npy"
        nchw = np.transpose(np.ascontiguousarray(rgb), (2, 0, 1))[None, ...]
        np.save(str(out_path), np.ascontiguousarray(nchw))
        lines.append(str(out_path.resolve()))

    if not lines:
        raise RuntimeError(f"校准图准备失败，无有效图片: {voc_split_dir}")

    dataset_txt = out_calib_dir / "dataset.txt"
    dataset_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    meta = {
        "voc_split_dir": str(voc_split_dir),
        "n_requested": int(n),
        "n_written": len(lines),
        "seed": int(seed),
        "imgsz": side,
        "prefer_class_names": list(prefer_class_names or []),
        "sources": [str(p) for p in picked[: len(lines)]],
    }
    import json

    (out_calib_dir / "calib_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("校准集已写: %s (%d 张)", dataset_txt, len(lines))
    return dataset_txt


def convert_onnx_to_rknn(
    *,
    onnx_path: Path,
    rknn_path: Path,
    imgsz: int,
    target_platform: str = "rk3588",
    do_quantization: bool = False,
    dataset_txt: Path | None = None,
    auto_hybrid: bool = True,
) -> Path:
    """调用 rknn-toolkit2 将友好 ONNX 转为 .rknn。

    ``do_quantization=True`` 时须提供 ``dataset_txt``（每行一张校准图路径）。
    DETR 类建议 ``auto_hybrid=True``，敏感层留浮点，减轻塌分。
    """
    try:
        from rknn.api import RKNN
    except ImportError as exc:
        raise ImportError(
            "未安装 rknn-toolkit2，无法转换。请在已装 toolkit2 的环境运行 "
            "（如瑞芯微 3588 的 toolkit2 conda），或设 RUN_CONVERT_ON=remote。"
        ) from exc

    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX 不存在: {onnx_path}")
    if do_quantization:
        if dataset_txt is None or not Path(dataset_txt).is_file():
            raise FileNotFoundError(
                "INT8 量化需要 dataset.txt（由 prepare_calib_dataset 生成）"
            )
    rknn_path.parent.mkdir(parents=True, exist_ok=True)

    rknn = RKNN(verbose=True)
    logger.info(
        "RKNN config platform=%s imgsz=%d quant=%s onnx=%s dataset=%s",
        target_platform,
        imgsz,
        do_quantization,
        onnx_path,
        dataset_txt,
    )
    # 校准图为 RGB JPEG；关闭 toolkit 默认的 RGB→BGR，与推理 RGB uint8 一致
    cfg_kwargs: dict[str, Any] = {
        "mean_values": [[0, 0, 0]],
        "std_values": [[255, 255, 255]],
        "target_platform": target_platform,
    }
    try:
        ret = rknn.config(**cfg_kwargs, quant_img_RGB2BGR=False)
    except TypeError:
        ret = rknn.config(**cfg_kwargs)
        if do_quantization:
            logger.warning(
                "当前 toolkit 无 quant_img_RGB2BGR；校准图已是 RGB，若精度异常再核对通道"
            )
    if ret != 0:
        raise RuntimeError(f"rknn.config 失败 ret={ret}")

    # toolkit2：不裁切时勿单独传 inputs（否则必须同时给 input_size_list）
    ret = rknn.load_onnx(model=str(onnx_path))
    if ret != 0:
        raise RuntimeError(
            f"rknn.load_onnx 失败 ret={ret}；请检查友好 ONNX 是否为单输入 images"
        )

    if do_quantization:
        # auto_hybrid：对难量化层自动混精（RT-DETR 注意力常见需要）
        try:
            ret = rknn.build(
                do_quantization=True,
                dataset=str(dataset_txt),
                auto_hybrid=bool(auto_hybrid),
            )
        except TypeError:
            ret = rknn.build(do_quantization=True, dataset=str(dataset_txt))
    else:
        ret = rknn.build(do_quantization=False)
    if ret != 0:
        rknn.release()
        raise RuntimeError(
            f"rknn.build 失败 ret={ret}。常见原因：GridSample 等算子不被 "
            f"当前 toolkit 支持，或量化校准集无效。友好 ONNX 已保留: {onnx_path}"
        )

    ret = rknn.export_rknn(str(rknn_path))
    rknn.release()
    if ret != 0:
        raise RuntimeError(f"rknn.export_rknn 失败 ret={ret}")
    if not rknn_path.is_file() or rknn_path.stat().st_size <= 0:
        raise RuntimeError(f"未生成有效 .rknn: {rknn_path}")
    logger.info("RKNN 已写出: %s (%d bytes)", rknn_path, rknn_path.stat().st_size)
    return rknn_path


def _letterbox_bgr(
    image: np.ndarray, imgsz: int
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize 短边适配到正方形 imgsz（无 padding，直接拉伸）。"""
    h, w = image.shape[:2]
    out = __import__("cv2").resize(image, (imgsz, imgsz), interpolation=__import__("cv2").INTER_LINEAR)
    # 冒烟用直接 resize；后处理按原图尺寸缩放框
    return out, 1.0, (w, h)


def postprocess_rtdetr(
    pred_logits: np.ndarray,
    pred_boxes: np.ndarray,
    *,
    orig_w: int,
    orig_h: int,
    num_classes: int,
    num_top_queries: int = 300,
    conf_thres: float = 0.25,
) -> list[tuple[float, float, float, float, float, int]]:
    """CPU 后处理：sigmoid → TopK → cxcywh 归一化框 → xyxy 像素。

    返回列表元素为 (x1, y1, x2, y2, score, class_id)。
    """
    logits = np.asarray(pred_logits)
    boxes = np.asarray(pred_boxes)
    if logits.ndim == 3:
        logits = logits[0]
    if boxes.ndim == 3:
        boxes = boxes[0]

    scores = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    flat = scores.reshape(-1)
    k = min(int(num_top_queries), flat.size)
    idx = np.argpartition(-flat, kth=k - 1)[:k]
    idx = idx[np.argsort(-flat[idx])]

    labels = (idx % int(num_classes)).astype(np.int64)
    q_idx = (idx // int(num_classes)).astype(np.int64)
    sel_scores = flat[idx]
    sel_boxes = boxes[q_idx]  # cxcywh normalized

    cx, cy, bw, bh = sel_boxes.T
    x1 = (cx - bw / 2.0) * orig_w
    y1 = (cy - bh / 2.0) * orig_h
    x2 = (cx + bw / 2.0) * orig_w
    y2 = (cy + bh / 2.0) * orig_h

    results: list[tuple[float, float, float, float, float, int]] = []
    for i in range(k):
        sc = float(sel_scores[i])
        if sc < conf_thres:
            continue
        results.append(
            (
                float(x1[i]),
                float(y1[i]),
                float(x2[i]),
                float(y2[i]),
                sc,
                int(labels[i]),
            )
        )
    return results


def _ensure_rknpu_drm_env() -> None:
    """Jawest 3588：NPU 走 DRM render 节点；默认 renderD129（fdab0000.npu）。"""
    if os.environ.get("RKNPU_DRM_DEVICE", "").strip():
        return
    for candidate in ("/dev/dri/renderD129", "/dev/dri/renderD128"):
        if Path(candidate).exists():
            os.environ["RKNPU_DRM_DEVICE"] = candidate
            logger.info("RKNPU_DRM_DEVICE=%s", candidate)
            return


def smoke_predict_rknn(
    *,
    rknn_path: Path,
    image_path: Path,
    out_image: Path,
    imgsz: int,
    class_names: Sequence[str],
    conf_thres: float = 0.25,
    num_top_queries: int = 300,
    target_platform: str = "rk3588",
) -> list[tuple[float, float, float, float, float, int]]:
    """在已装 RKNN runtime 的环境加载 .rknn 并画框。

    板上优先 ``rknnlite``；需能读写 NPU DRM（``video`` 组或 root）。
    """
    import cv2

    _ensure_rknpu_drm_env()

    if not rknn_path.is_file():
        raise FileNotFoundError(f"RKNN 不存在: {rknn_path}")
    if not image_path.is_file():
        raise FileNotFoundError(f"冒烟图不存在: {image_path}")

    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"无法读图: {image_path}")
    orig_h, orig_w = image.shape[:2]
    # 训练侧 ConvertPILImage 为 RGB /255；RKNN mean=0 std=255 对应 uint8
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    inp, _, _ = _letterbox_bgr(rgb, imgsz)
    blob = np.expand_dims(inp, 0)

    outputs = None
    # 1) 板上 runtime：rknnlite
    try:
        from rknnlite.api import RKNNLite

        rknn = RKNNLite(verbose=True)
        ret = rknn.load_rknn(str(rknn_path))
        if ret != 0:
            raise RuntimeError(f"RKNNLite.load_rknn 失败 ret={ret}")
        ret = rknn.init_runtime()
        if ret != 0:
            rknn.release()
            raise RuntimeError(
                f"RKNNLite.init_runtime 失败 ret={ret}；"
                f"请确认用户在 video/render 组，且 RKNPU_DRM_DEVICE 指向 NPU "
                f"（本机常见 /dev/dri/renderD129）"
            )
        outputs = rknn.inference(inputs=[blob])
        rknn.release()
    except ImportError:
        logger.info("无 rknnlite，改用 rknn.api.RKNN")
    except Exception as exc:
        logger.warning("RKNNLite 推理失败: %s；尝试 toolkit2 RKNN", exc)

    # 2) toolkit2 RKNN（PC 连板或板上兼容）
    if outputs is None:
        from rknn.api import RKNN

        rknn = RKNN(verbose=True)
        ret = rknn.load_rknn(str(rknn_path))
        if ret != 0:
            raise RuntimeError(f"load_rknn 失败 ret={ret}")
        try:
            ret = rknn.init_runtime(target=target_platform)
        except Exception as exc:
            logger.warning("init_runtime(target=%s) 异常: %s", target_platform, exc)
            ret = -1
        if ret != 0:
            logger.warning(
                "init_runtime(target=%s) 失败 ret=%s，尝试无 target",
                target_platform,
                ret,
            )
            try:
                ret = rknn.init_runtime()
            except Exception as exc:
                rknn.release()
                raise RuntimeError(f"init_runtime 失败: {exc}") from exc
            if ret != 0:
                rknn.release()
                raise RuntimeError(f"init_runtime 失败 ret={ret}")
        outputs = rknn.inference(inputs=[blob])
        rknn.release()

    if not outputs or len(outputs) < 2:
        raise RuntimeError(f"推理输出异常: {type(outputs)} len={len(outputs) if outputs else 0}")

    pred_logits, pred_boxes = outputs[0], outputs[1]
    dets = postprocess_rtdetr(
        pred_logits,
        pred_boxes,
        orig_w=orig_w,
        orig_h=orig_h,
        num_classes=len(class_names),
        num_top_queries=num_top_queries,
        conf_thres=conf_thres,
    )

    vis = image.copy()
    for x1, y1, x2, y2, sc, cid in dets:
        x1i, y1i = int(max(0, x1)), int(max(0, y1))
        x2i, y2i = int(min(orig_w - 1, x2)), int(min(orig_h - 1, y2))
        if x2i <= x1i or y2i <= y1i:
            continue
        name = class_names[cid] if 0 <= cid < len(class_names) else str(cid)
        cv2.rectangle(vis, (x1i, y1i), (x2i, y2i), (0, 255, 0), 2)
        cv2.putText(
            vis,
            f"{name} {sc:.2f}",
            (x1i, max(0, y1i - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    out_image.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_image), vis)
    logger.info("冒烟完成 dets=%d out=%s", len(dets), out_image)
    return dets


def _ssh_base(host: str, port: int, user: str, password: str) -> list[str]:
    return [
        "sshpass",
        "-p",
        password,
        "ssh",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ConnectTimeout=15",
        "-p",
        str(port),
        f"{user}@{host}",
    ]


def _scp_to(
    local: Path,
    remote_path: str,
    *,
    host: str,
    port: int,
    user: str,
    password: str,
) -> None:
    cmd = [
        "sshpass",
        "-p",
        password,
        "scp",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-P",
        str(port),
        str(local),
        f"{user}@{host}:{remote_path}",
    ]
    subprocess.run(cmd, check=True)


def _scp_from(
    remote_path: str,
    local: Path,
    *,
    host: str,
    port: int,
    user: str,
    password: str,
) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "sshpass",
        "-p",
        password,
        "scp",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-P",
        str(port),
        f"{user}@{host}:{remote_path}",
        str(local),
    ]
    subprocess.run(cmd, check=True)


def _scp_dir_to(
    local_dir: Path,
    remote_dir: str,
    *,
    host: str,
    port: int,
    user: str,
    password: str,
) -> None:
    """上传目录（含内容）到远端 remote_dir。"""
    remote_parent = remote_dir.rstrip("/")
    ssh = _ssh_base(host, port, user, password)
    subprocess.run(ssh + [f"mkdir -p {remote_parent}"], check=True)
    cmd = [
        "sshpass",
        "-p",
        password,
        "scp",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-P",
        str(port),
        "-r",
        str(local_dir),
        f"{user}@{host}:{remote_parent}/",
    ]
    subprocess.run(cmd, check=True)


def run_remote_convert_smoke(
    *,
    onnx_path: Path,
    smoke_image: Path | None,
    out_dir: Path,
    imgsz: int,
    class_names: Sequence[str],
    conf_thres: float,
    remote_host: str,
    remote_port: int,
    remote_user: str,
    remote_python: str,
    remote_workdir: str,
    password: str,
    do_quantization: bool = False,
    dataset_txt: Path | None = None,
    rknn_name: str = "",
) -> tuple[Path, Path | None]:
    """上传 ONNX（及冒烟图/校准集）到 3588，板上转换并可选冒烟，再拉回产物。"""
    remote_dir = remote_workdir.rstrip("/")
    ssh = _ssh_base(remote_host, remote_port, remote_user, password)
    subprocess.run(ssh + [f"mkdir -p {remote_dir}"], check=True)

    remote_onnx = f"{remote_dir}/{onnx_path.name}"
    rknn_file = rknn_name or Path(onnx_path.name).with_suffix(".rknn").name
    remote_rknn = f"{remote_dir}/{rknn_file}"
    remote_script = f"{remote_dir}/convert_rtdetr_rknn.py"
    _scp_to(
        onnx_path,
        remote_onnx,
        host=remote_host,
        port=remote_port,
        user=remote_user,
        password=password,
    )
    _scp_to(
        Path(__file__).resolve(),
        remote_script,
        host=remote_host,
        port=remote_port,
        user=remote_user,
        password=password,
    )

    remote_dataset = ""
    if do_quantization:
        if dataset_txt is None or not dataset_txt.is_file():
            raise FileNotFoundError("远端 INT8 需要本机已生成的 dataset.txt")
        calib_dir = dataset_txt.parent
        remote_calib = f"{remote_dir}/{calib_dir.name}"
        # 先清空远端校准目录，避免旧文件名（含空格）残留进 dataset.txt
        subprocess.run(ssh + [f"rm -rf {remote_calib}"], check=True)
        _scp_dir_to(
            calib_dir,
            remote_dir,
            host=remote_host,
            port=remote_port,
            user=remote_user,
            password=password,
        )
        remote_dataset = f"{remote_calib}/dataset.txt"
        # 远端 dataset.txt 仍是本机绝对路径 → 板上重写为远端 images 路径
        # 只收四位序号.jpg，路径禁止空白
        rewrite = (
            f"python3 - <<'PY'\n"
            f"from pathlib import Path\n"
            f"calib = Path('{remote_calib}')\n"
            f"img_dir = calib / 'images'\n"
            f"lines = sorted(str(p.resolve()) for p in img_dir.glob('[0-9][0-9][0-9][0-9].npy'))\n"
            f"if not lines:\n"
            f"    lines = sorted(str(p.resolve()) for p in img_dir.glob('[0-9][0-9][0-9][0-9].jpg'))\n"
            f"bad = [x for x in lines if ' ' in x]\n"
            f"if bad: raise SystemExit('calib path has space: ' + bad[0])\n"
            f"if not lines: raise SystemExit('no calib npy/jpg')\n"
            f"(calib / 'dataset.txt').write_text('\\n'.join(lines)+'\\n')\n"
            f"print('remote_dataset', len(lines), lines[0])\n"
            f"PY"
        )
        subprocess.run(ssh + [rewrite], check=True)

    remote_smoke = ""
    remote_vis = ""
    if smoke_image is not None and smoke_image.is_file():
        remote_smoke = f"{remote_dir}/{smoke_image.name}"
        remote_vis = f"{remote_dir}/smoke_vis.jpg"
        _scp_to(
            smoke_image,
            remote_smoke,
            host=remote_host,
            port=remote_port,
            user=remote_user,
            password=password,
        )

    names_csv = ",".join(class_names)
    # 板上：NPU DRM 常为 renderD129；访问 /dev/dri/card* 需 video 组 → 用 sudo -n
    # 板上以 STAGE=convert_smoke 跑本脚本的远端模式（读环境变量）
    env_prefix = (
        f"STAGE=convert_smoke "
        f"ONNX_PATH={remote_onnx} "
        f"RKNN_PATH={remote_rknn} "
        f"IMGSZ={imgsz} "
        f"CLASS_NAMES='{names_csv}' "
        f"CONF_THRES={conf_thres} "
        f"SMOKE_IMAGE='{remote_smoke}' "
        f"SMOKE_OUT='{remote_vis}' "
        f"DO_QUANTIZATION={'1' if do_quantization else '0'} "
        f"DATASET_TXT='{remote_dataset}' "
        f"AUTO_HYBRID=1 "
        f"RKNPU_DRM_DEVICE=/dev/dri/renderD129 "
    )
    # toolkit 会在 cwd 写 check*.onnx；转换可用普通用户，冒烟须能开 NPU → sudo -n。
    remote_cmd = (
        f"cd {remote_dir} && "
        f"sudo -n rm -f {remote_dir}/check*.onnx 2>/dev/null; "
        f"rm -f {remote_dir}/check*.onnx 2>/dev/null; "
        f"sudo -n chown -R {remote_user}:{remote_user} {remote_dir}; "
        f"sudo -n env {env_prefix}{remote_python} {remote_script}"
    )
    logger.info("远端执行: %s", remote_cmd)
    subprocess.run(ssh + [remote_cmd], check=True)

    local_rknn = out_dir / Path(remote_rknn).name
    _scp_from(
        remote_rknn,
        local_rknn,
        host=remote_host,
        port=remote_port,
        user=remote_user,
        password=password,
    )
    local_vis: Path | None = None
    if remote_vis:
        local_vis = out_dir / "smoke_vis.jpg"
        _scp_from(
            remote_vis,
            local_vis,
            host=remote_host,
            port=remote_port,
            user=remote_user,
            password=password,
        )
    return local_rknn, local_vis


def run_stage_convert_smoke_from_env() -> None:
    """远端自调用：只做 convert + 可选 smoke（由环境变量驱动）。"""
    onnx_path = Path(os.environ["ONNX_PATH"])
    rknn_path = Path(os.environ["RKNN_PATH"])
    imgsz = int(os.environ.get("IMGSZ", "640"))
    class_names = [x.strip() for x in os.environ.get("CLASS_NAMES", "defect").split(",") if x.strip()]
    conf_thres = float(os.environ.get("CONF_THRES", "0.25"))
    smoke_image = os.environ.get("SMOKE_IMAGE", "").strip()
    smoke_out = os.environ.get("SMOKE_OUT", "").strip()
    do_quant = os.environ.get("DO_QUANTIZATION", "0").strip() in {"1", "true", "True", "yes"}
    dataset_txt_raw = os.environ.get("DATASET_TXT", "").strip()
    dataset_txt = Path(dataset_txt_raw) if dataset_txt_raw else None
    auto_hybrid = os.environ.get("AUTO_HYBRID", "1").strip() not in {"0", "false", "False", "no"}

    convert_onnx_to_rknn(
        onnx_path=onnx_path,
        rknn_path=rknn_path,
        imgsz=imgsz,
        do_quantization=do_quant,
        dataset_txt=dataset_txt,
        auto_hybrid=auto_hybrid,
    )
    if smoke_image and smoke_out:
        dets = smoke_predict_rknn(
            rknn_path=rknn_path,
            image_path=Path(smoke_image),
            out_image=Path(smoke_out),
            imgsz=imgsz,
            class_names=class_names,
            conf_thres=conf_thres,
        )
        # 坐标合法性粗检
        import cv2

        img = cv2.imread(smoke_image)
        h, w = img.shape[:2]
        for x1, y1, x2, y2, _, _ in dets:
            if x1 < -1 or y1 < -1 or x2 > w + 1 or y2 > h + 1:
                raise RuntimeError(f"框越界: {(x1, y1, x2, y2)} image={w}x{h}")
        logger.info("远端冒烟坐标检查通过 dets=%d", len(dets))


def main(
    *,
    checkpoint: Path,
    model_yml: Path,
    out_dir: Path,
    imgsz: int,
    num_classes: int,
    class_names: Sequence[str],
    smoke_image: Path | None,
    conf_thres: float,
    run_convert_on: str,
    do_export: bool,
    do_convert: bool,
    do_smoke: bool,
    remote_host: str,
    remote_port: int,
    remote_user: str,
    remote_python: str,
    remote_workdir: str,
    do_quantization: bool = False,
    voc_calib_dir: Path | None = None,
    calib_n: int = 100,
    calib_seed: int = 42,
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / f"rtdetr_rknn_imgsz{imgsz}.onnx"
    quant_tag = "i8" if do_quantization else "fp"
    rknn_path = out_dir / f"rtdetr_rknn_imgsz{imgsz}_{quant_tag}.rknn"

    if do_export:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"CHECKPOINT 不存在: {checkpoint}")
        if not model_yml.is_file():
            raise FileNotFoundError(f"MODEL_YML 不存在: {model_yml}")
        export_rknn_onnx(
            checkpoint=checkpoint,
            model_yml=model_yml,
            output_onnx=onnx_path,
            imgsz=imgsz,
            num_classes=num_classes,
        )

    dataset_txt: Path | None = None
    if do_quantization and (do_convert or (run_convert_on or "").strip().lower() == "remote"):
        if voc_calib_dir is None or not voc_calib_dir.is_dir():
            raise FileNotFoundError(
                "DO_QUANTIZATION=True 时需要 VOC_CALIB_DIR（含 JPEGImages 的 split 目录）"
            )
        dataset_txt = prepare_calib_dataset(
            voc_split_dir=voc_calib_dir,
            out_calib_dir=out_dir / "calib",
            imgsz=imgsz,
            n=int(calib_n),
            seed=int(calib_seed),
            prefer_class_names=class_names,
        )

    mode = (run_convert_on or "local").strip().lower()
    if do_convert or do_smoke:
        if mode == "remote":
            password = os.environ.get("RK3588_SSH_PASS", "").strip()
            if not password:
                raise RuntimeError("远端转换需要环境变量 RK3588_SSH_PASS")
            if not onnx_path.is_file():
                raise FileNotFoundError(f"缺少 ONNX，请先导出: {onnx_path}")
            local_rknn, local_vis = run_remote_convert_smoke(
                onnx_path=onnx_path,
                smoke_image=smoke_image if do_smoke else None,
                out_dir=out_dir,
                imgsz=imgsz,
                class_names=class_names,
                conf_thres=conf_thres,
                remote_host=remote_host,
                remote_port=remote_port,
                remote_user=remote_user,
                remote_python=remote_python,
                remote_workdir=remote_workdir,
                password=password,
                do_quantization=do_quantization,
                dataset_txt=dataset_txt,
                rknn_name=rknn_path.name,
            )
            logger.info("远端产物: rknn=%s vis=%s", local_rknn, local_vis)
            return

        if do_convert:
            convert_onnx_to_rknn(
                onnx_path=onnx_path,
                rknn_path=rknn_path,
                imgsz=imgsz,
                do_quantization=do_quantization,
                dataset_txt=dataset_txt,
            )
        if do_smoke:
            if smoke_image is None or not smoke_image.is_file():
                raise FileNotFoundError("DO_SMOKE=True 时需要有效 SMOKE_IMAGE")
            smoke_predict_rknn(
                rknn_path=rknn_path,
                image_path=smoke_image,
                out_image=out_dir / "smoke_vis.jpg",
                imgsz=imgsz,
                class_names=class_names,
                conf_thres=conf_thres,
            )


if __name__ == "__main__":
    # 远端自调用入口（由 run_remote_convert_smoke 设置 STAGE）
    if os.environ.get("STAGE", "").strip() == "convert_smoke":
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
        run_stage_convert_smoke_from_env()
        raise SystemExit(0)

    # IDE 直接运行：只改下面变量
    TRAIN_DIR = _TRAIN_DIR
    DETECT_CORE_ROOT = _DETECT_CORE_ROOT
    SCANLY_DIR = TRAIN_DIR.parent

    # v3.3.16 示例路径（本机归档盘）；板上/训练机请改成实际路径
    CHECKPOINT = Path(
        "/Volumes/shunyao-h1/训练结果/scanly/v3.3/v3.3.16/3.3.16.pth"
    )
    MODEL_YML = DETECT_CORE_ROOT / "configs" / "core" / "core_r18vd_scanly.yml"
    OUT_DIR = Path("/tmp/scanly_rtdetr_rknn_v3316_i8")
    IMGSZ = 640  # 可改；与训练对齐时用 1024
    NUM_CLASSES = 3
    CLASS_NAMES = ["GlueSeam", "Tackless", "GlueGap"]
    SMOKE_IMAGE = Path(
        "/Volumes/shunyao-h1/训练结果/scanly/v3.3/v3.3.16/vis"
    )  # 若为目录，下面自动取一张 jpg
    CONF_THRES = 0.1  # 640 冒烟（相对 1024 训）可再降；正式阈值另评

    # INT8 PTQ：从训练 VOC split 抽样校准（不需要标签参与计算，只用于分布估计）
    DO_QUANTIZATION = True
    VOC_CALIB_DIR = SCANLY_DIR / "样本数据" / "cam-all-1105-voc" / "train"
    CALIB_N = 100  # 建议 50～200；越多越稳、转换越慢
    CALIB_SEED = 42

    DO_EXPORT = True
    DO_CONVERT = True
    DO_SMOKE = True
    # local：本机需有 rknn-toolkit2；remote：导出在本机，转换+冒烟在 3588
    RUN_CONVERT_ON = "remote"

    REMOTE_HOST = "192.168.2.123"
    REMOTE_PORT = 22
    REMOTE_USER = "shunyao"
    REMOTE_PYTHON = "/home/shunyao/miniforge3/envs/toolkit2/bin/python"
    REMOTE_WORKDIR = "/home/shunyao/rknn_scanly_v3316_i8"

    smoke_path: Path | None = Path(SMOKE_IMAGE) if SMOKE_IMAGE else None
    if smoke_path is not None and smoke_path.is_dir():
        jpgs = sorted(smoke_path.glob("*.jpg")) + sorted(smoke_path.glob("*.png"))
        # 跳过 AppleDouble
        jpgs = [p for p in jpgs if not p.name.startswith("._")]
        smoke_path = jpgs[0] if jpgs else None

    main(
        checkpoint=resolve_path(CHECKPOINT, base=TRAIN_DIR),
        model_yml=resolve_path(MODEL_YML, base=TRAIN_DIR),
        out_dir=resolve_path(OUT_DIR, base=TRAIN_DIR),
        imgsz=int(IMGSZ),
        num_classes=int(NUM_CLASSES),
        class_names=list(CLASS_NAMES),
        smoke_image=smoke_path,
        conf_thres=float(CONF_THRES),
        run_convert_on=str(RUN_CONVERT_ON),
        do_export=bool(DO_EXPORT),
        do_convert=bool(DO_CONVERT),
        do_smoke=bool(DO_SMOKE),
        remote_host=str(REMOTE_HOST),
        remote_port=int(REMOTE_PORT),
        remote_user=str(REMOTE_USER),
        remote_python=str(REMOTE_PYTHON),
        remote_workdir=str(REMOTE_WORKDIR),
        do_quantization=bool(DO_QUANTIZATION),
        voc_calib_dir=resolve_path(VOC_CALIB_DIR, base=TRAIN_DIR),
        calib_n=int(CALIB_N),
        calib_seed=int(CALIB_SEED),
    )
