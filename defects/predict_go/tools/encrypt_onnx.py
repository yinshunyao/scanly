#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""将已有明文 ONNX（含 RT-DETRv2）加密为 Go 推理用 .onnx.enc + meta + key。

不调用 Ultralytics 导出；与 convert_2_onnx.py 共用 model_crypto 密文格式。
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
_TRAIN = _ROOT.parents[1] / "train"
if str(_TRAIN) not in sys.path:
    sys.path.insert(0, str(_TRAIN))

from model_crypto import (  # noqa: E402
    decrypt_bytes,
    encrypt_bytes,
    generate_aes_key,
    load_key_file,
    save_key_file,
)

logger = logging.getLogger(__name__)


def write_meta(
    path: Path,
    *,
    model_id: str,
    task: str,
    kind: str,
    imgsz: int,
    names: dict[str, str],
    precision: str = "fp32",
) -> None:
    payload: dict[str, Any] = {
        "model_id": str(model_id or ""),
        "task": str(task),
        "kind": str(kind),
        "imgsz": int(imgsz),
        "names": names,
        "precision": str(precision or "fp32"),
        "half": str(precision).lower() in {"fp16", "float16", "half", "16"},
        "encrypted": True,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def encrypt_onnx_file(
    *,
    onnx_path: Path,
    output_dir: Path,
    model_id: str,
    task: str,
    kind: str,
    imgsz: int,
    names: dict[str, str],
    aes_key_path: Path | None,
    keep_plain: bool,
    verify: bool,
    precision: str = "fp32",
) -> dict[str, str]:
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX 不存在: {onnx_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = model_id.strip() or onnx_path.stem
    enc_dest = output_dir / f"{stem}.onnx.enc"
    meta_dest = output_dir / f"{stem}.meta.json"
    key_dest = aes_key_path if aes_key_path is not None else output_dir / f"{stem}.key.json"

    if key_dest.is_file():
        key, _ = load_key_file(key_dest)
        logger.info("复用 AES 密钥: %s", key_dest)
    else:
        key = generate_aes_key()
        save_key_file(key_dest, key, model_id=stem)
        logger.info("已生成 AES 密钥: %s", key_dest)

    plain = onnx_path.read_bytes()
    enc_dest.write_bytes(encrypt_bytes(plain, key))
    write_meta(
        meta_dest,
        model_id=stem,
        task=task,
        kind=kind,
        imgsz=imgsz,
        names=names,
        precision=precision,
    )
    if verify:
        restored = decrypt_bytes(enc_dest.read_bytes(), key)
        if restored != plain:
            raise RuntimeError("加密往返校验失败")
        logger.info("加密往返校验通过")
    if keep_plain:
        logger.info("保留明文（请人工删除后再交付）: %s", onnx_path)
    else:
        logger.info("未删除明文（本脚本默认不删源 ONNX）: %s", onnx_path)
    logger.info("密文: %s", enc_dest)
    logger.info("元数据: %s", meta_dest)
    return {"enc": str(enc_dest), "meta": str(meta_dest), "key": str(key_dest)}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    # —— 输入（改完直接运行）——
    # 4090 打包：把明文放到 models/v3.3.24/3.3.24.onnx（或改 ONNX_PATH 指向训练机 best.onnx）
    ONNX_PATH = _ROOT / "models" / "v3.3.24" / "3.3.24.onnx"
    OUTPUT_DIR = _ROOT / "models" / "v3.3.24"
    MODEL_ID = "3.3.24"
    TASK = "detect"
    KIND = "rtdetr"  # yolo | rtdetr
    IMGSZ = 1024
    NAMES = {
        "0": "GlueSeam",
        "1": "Tackless",
        "2": "GlueGap",
        "3": "ClampGlue",
        "4": "GlueResidue",
        "5": "Longer",
        "6": "ResidualTape",
    }
    PRECISION = "fp32"
    # 空=在 OUTPUT_DIR 新建 {MODEL_ID}.key.json；已有则复用
    AES_KEY_PATH = ""
    KEEP_PLAIN_ONNX = True
    VERIFY_ROUNDTRIP = True

    key_path = Path(AES_KEY_PATH).expanduser() if str(AES_KEY_PATH).strip() else None
    if key_path is not None and not key_path.is_absolute():
        key_path = (_ROOT / key_path).resolve()
    encrypt_onnx_file(
        onnx_path=Path(ONNX_PATH).expanduser().resolve(),
        output_dir=Path(OUTPUT_DIR).expanduser().resolve(),
        model_id=MODEL_ID,
        task=TASK,
        kind=KIND,
        imgsz=IMGSZ,
        names=NAMES,
        aes_key_path=key_path,
        keep_plain=KEEP_PLAIN_ONNX,
        verify=VERIFY_ROUNDTRIP,
        precision=PRECISION,
    )


if __name__ == "__main__":
    main()
