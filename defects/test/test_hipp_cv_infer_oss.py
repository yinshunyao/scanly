#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Detail  : 扫描本地图片目录 → 上传阿里云 OSS → 用公网预签名 URL 调 hipp-cv 推理。
#           改下方 __main__ 变量后在 IDE 运行。依赖：oss2、urllib。

from __future__ import annotations

import json
import mimetypes
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib import error, request
from urllib.parse import quote
from uuid import uuid4

_TEST_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TEST_DIR.parents[2]

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_kv_file(path: Path) -> dict[str, str]:
    """从 .env / markdown 中抽取 KEY=VALUE（忽略注释与空行）。"""
    text = path.read_text(encoding="utf-8")
    out: dict[str, str] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$", s)
        if not m:
            continue
        key, raw = m.group(1), m.group(2).strip()
        if (raw.startswith('"') and raw.endswith('"')) or (
            raw.startswith("'") and raw.endswith("'")
        ):
            raw = raw[1:-1]
        out[key] = raw
    return out


def resolve_oss_settings(
    *,
    config_file: str = "",
    env: dict[str, str] | None = None,
) -> dict[str, str]:
    """优先环境变量，再合并 config_file 中的 OSS_*。"""
    merged: dict[str, str] = {}
    if config_file:
        p = Path(config_file).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"OSS 配置文件不存在: {p}")
        merged.update(load_kv_file(p))
    src = env if env is not None else os.environ
    for key in (
        "OSS_ACCESS_KEY_ID",
        "OSS_ACCESS_KEY_SECRET",
        "OSS_BUCKET",
        "OSS_ENDPOINT_PUBLIC",
        "OSS_ENDPOINT_INTERNAL",
        "OSS_REGION",
    ):
        val = str(src.get(key) or "").strip()
        if val:
            merged[key] = val
    need = ("OSS_ACCESS_KEY_ID", "OSS_ACCESS_KEY_SECRET", "OSS_BUCKET", "OSS_ENDPOINT_PUBLIC")
    missing = [k for k in need if not str(merged.get(k) or "").strip()]
    if missing:
        raise RuntimeError(
            "OSS 配置不完整，缺少: "
            + ", ".join(missing)
            + "（可设环境变量，或在 __main__ 填 OSS_CONFIG_FILE）"
        )
    return merged


def list_images(image_dir: Path, *, recursive: bool = True) -> list[Path]:
    if not image_dir.is_dir():
        raise NotADirectoryError(f"不是目录: {image_dir}")
    pattern = "**/*" if recursive else "*"
    paths = [
        p
        for p in sorted(image_dir.glob(pattern))
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    ]
    return paths


def upload_image_get_url(
    local_path: Path,
    *,
    oss: dict[str, str],
    object_prefix: str,
    sign_expire_sec: int = 3600,
    object_name: str = "",
) -> tuple[str, str]:
    """上传本地图，返回 (object_key, 公网可访问的预签名 GET URL)。

    object_name 为空时用本地文件名；尽量保留原名（仅去掉路径分隔符）。
    Content-Disposition 带原文件名，控制台/下载可见。
    """
    try:
        import oss2
    except ImportError as exc:
        raise RuntimeError("请先安装 oss2：pip install oss2") from exc

    ak = oss["OSS_ACCESS_KEY_ID"]
    sk = oss["OSS_ACCESS_KEY_SECRET"]
    bucket_name = oss["OSS_BUCKET"]
    endpoint = oss["OSS_ENDPOINT_PUBLIC"].rstrip("/")
    auth = oss2.Auth(ak, sk)
    bucket = oss2.Bucket(auth, endpoint, bucket_name)

    original_name = (object_name or local_path.name).strip() or local_path.name
    # OSS key：保留可读原名；仅替换路径分隔与首尾空白
    safe_name = (
        original_name.replace("\\", "/").split("/")[-1].strip() or local_path.name
    )
    key = f"{object_prefix.rstrip('/')}/{safe_name}"
    mime = mimetypes.guess_type(str(local_path))[0] or "application/octet-stream"
    # RFC 5987：控制台/下载展示原文件名
    disp = (
        f"inline; filename=\"{safe_name}\"; "
        f"filename*=UTF-8''{quote(safe_name)}"
    )
    bucket.put_object_from_file(
        key,
        str(local_path),
        headers={"Content-Type": mime, "Content-Disposition": disp},
    )
    url = bucket.sign_url("GET", key, int(sign_expire_sec))
    # oss2 有时返回 http；统一 https，便于跨网拉取
    if url.startswith("http://"):
        url = "https://" + url[len("http://") :]
    return key, url


def post_infer(
    infer_url: str,
    *,
    api_key: str,
    image_url: str,
    image_filename: str = "",
    external_id: str = "",
    extra: dict[str, Any] | None = None,
    timeout: float = 180.0,
) -> tuple[int, dict[str, Any]]:
    body: dict[str, Any] = {"image_url": image_url}
    fname = (image_filename or "").strip()
    if fname:
        body["image_filename"] = fname
    eid = (external_id or "").strip()
    if eid:
        body["external_id"] = eid
    if extra:
        body.update(extra)
    raw_body = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = request.Request(
        infer_url,
        data=raw_body,
        headers={
            "Content-Type": "application/json",
            "X-Api-Key": api_key,
        },
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            status = int(resp.status)
    except error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        status = int(exc.code)
    except error.URLError as exc:
        raise RuntimeError(f"无法连接 hipp-cv: {exc}") from exc
    parsed: dict[str, Any] = json.loads(raw) if raw else {}
    return status, parsed


def run_directory_infer(
    *,
    image_dir: str | Path,
    infer_url: str,
    api_key: str,
    oss_config_file: str = "",
    output_dir: str | Path | None = None,
    recursive: bool = True,
    limit: int = 0,
    object_prefix: str = "",
    sign_expire_sec: int = 3600,
    infer_extra: dict[str, Any] | None = None,
    stop_on_error: bool = False,
    pre_annos_by_external: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """对目录内每张图：OSS 上传 → hipp-cv infer；结果写入 output_dir。

    pre_annos_by_external: 可选，key 为 relative path / 文件名，value 为 metric 预标注数组。
    """
    api_key = (api_key or "").strip()
    if not api_key:
        raise ValueError("请配置 hipp-cv 买家 ApiKey（X-Api-Key）")
    infer_url = (infer_url or "").strip()
    if not infer_url.startswith("http"):
        raise ValueError("infer_url 须为 http(s) 完整地址")

    oss = resolve_oss_settings(config_file=oss_config_file)
    root = Path(image_dir).expanduser().resolve()
    images = list_images(root, recursive=recursive)
    if limit and limit > 0:
        images = images[: int(limit)]
    if not images:
        raise FileNotFoundError(f"目录下无图片: {root}")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    prefix = (object_prefix or f"temp/scanly-hipp-cv/{run_id}").strip("/")
    out_root = Path(output_dir) if output_dir else (_TEST_DIR / "output" / f"hipp_cv_{run_id}")
    out_root.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "infer_url": infer_url,
        "image_dir": str(root),
        "oss_bucket": oss["OSS_BUCKET"],
        "object_prefix": prefix,
        "count": len(images),
        "ok": 0,
        "fail": 0,
        "items": [],
    }

    print(f"图片 {len(images)} 张 → OSS `{oss['OSS_BUCKET']}/{prefix}` → {infer_url}")
    print(f"结果目录: {out_root}")

    for i, path in enumerate(images, start=1):
        rel = path.relative_to(root).as_posix()
        item: dict[str, Any] = {"index": i, "file": rel, "local": str(path)}
        t0 = time.perf_counter()
        try:
            size = path.stat().st_size
            if size > 8 * 1024 * 1024:
                print(f"[{i}/{len(images)}] 跳过（>8MiB）: {rel}")
                item["ok"] = False
                item["error"] = "图片超过 hipp-cv 8MiB 限制"
                summary["fail"] += 1
                summary["items"].append(item)
                if stop_on_error:
                    break
                continue

            # 相对路径作 external_id，便于 metric 对照原图；OSS key 用 basename
            original_name = path.name
            key, image_url = upload_image_get_url(
                path,
                oss=oss,
                object_prefix=prefix,
                sign_expire_sec=sign_expire_sec,
                object_name=original_name,
            )
            item["oss_key"] = key
            item["image_url"] = image_url
            item["image_filename"] = original_name
            item["external_id"] = rel
            extra: dict[str, Any] = dict(infer_extra or {})
            if pre_annos_by_external:
                pre = (
                    pre_annos_by_external.get(rel)
                    or pre_annos_by_external.get(original_name)
                    or pre_annos_by_external.get(Path(original_name).stem)
                )
                if pre:
                    extra["pre_annos"] = pre
            status, payload = post_infer(
                infer_url,
                api_key=api_key,
                image_url=image_url,
                image_filename=original_name,
                external_id=rel,
                extra=extra or None,
            )
            item["http_status"] = status
            item["elapsed_ms"] = int((time.perf_counter() - t0) * 1000)
            item["response"] = payload
            # 成功：HTTP 200 且含 result；失败常为 {code, message}
            ok = status == 200 and isinstance(payload.get("result"), (dict, list, str))
            if status == 200 and payload.get("code") and "result" not in payload:
                ok = False
            item["ok"] = ok
            if ok:
                summary["ok"] += 1
            else:
                summary["fail"] += 1
                item["error"] = (
                    payload.get("message")
                    or payload.get("detail")
                    or (str(payload.get("code")) if payload.get("code") else f"HTTP {status}")
                )

            stem = Path(rel).with_suffix("").as_posix().replace("/", "__")
            (out_root / f"{i:04d}_{stem}.json").write_text(
                json.dumps(item, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(
                f"[{i}/{len(images)}] "
                f"{'OK' if ok else 'FAIL'} HTTP {status} "
                f"{item.get('elapsed_ms')}ms  {rel}"
            )
            if not ok and stop_on_error:
                break
        except Exception as exc:
            item["ok"] = False
            item["error"] = str(exc)
            item["elapsed_ms"] = int((time.perf_counter() - t0) * 1000)
            summary["fail"] += 1
            summary["items"].append(item)
            print(f"[{i}/{len(images)}] ERR {rel}: {exc}", file=sys.stderr)
            if stop_on_error:
                break
            continue

        summary["items"].append(item)

    summary_path = out_root / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"完成: ok={summary['ok']} fail={summary['fail']} → {summary_path}"
    )
    return summary


if __name__ == "__main__":
    # —— 改这里 ——
    IMAGE_DIR = str(
        _REPO_ROOT
        / "scanly/samples/cam-all-1105-voc/test-1111/JPEGImages"
    )
    INFER_URL = (
        "https://hipp.site/cv/api/v1/infer/27aae02f-70f6-462d-a93d-d635207e7858"
    )
    # hipp-cv 用户端签发的 ApiKey（勿提交真实值；也可填文件路径）
    API_KEY = ""
    API_KEY_FILE = ""  # 若填路径，优先读文件第一行

    # OSS：默认读仓库内云配置说明（含 KEY=）；也可用环境变量覆盖
    OSS_CONFIG_FILE = str(_REPO_ROOT / "study/配置信息/云服务重要信息.md")
    OBJECT_PREFIX = ""  # 空则自动 temp/scanly-hipp-cv/<run_id>
    # 阿里云 AccessKey 签名 URL 最长约 7 天
    SIGN_EXPIRE_SEC = 7 * 24 * 3600

    OUTPUT_DIR = ""  # 空则写到 test/output/hipp_cv_<run_id>
    RECURSIVE = False  # JPEGImages 目录内平铺
    LIMIT = 0  # 0=全部；调试可改成 1
    STOP_ON_ERROR = False
    # 可选：覆盖 listing 默认 prompt/task 等
    INFER_EXTRA: dict[str, Any] | None = None

    # —— 组装并运行 ——
    key = (API_KEY or "").strip()
    if API_KEY_FILE:
        key = Path(API_KEY_FILE).expanduser().read_text(encoding="utf-8").strip().splitlines()[0].strip()
    if not key:
        key = (os.environ.get("HIPP_CV_API_KEY") or "").strip()
    if not key:
        raise SystemExit(
            "请设置 API_KEY / API_KEY_FILE，或环境变量 HIPP_CV_API_KEY"
        )

    img_dir = Path(IMAGE_DIR).expanduser()
    if not img_dir.is_dir():
        raise SystemExit(f"IMAGE_DIR 不存在或不是目录: {img_dir}")

    try:
        run_directory_infer(
            image_dir=img_dir,
            infer_url=INFER_URL,
            api_key=key,
            oss_config_file=OSS_CONFIG_FILE,
            output_dir=OUTPUT_DIR or None,
            recursive=RECURSIVE,
            limit=LIMIT,
            object_prefix=OBJECT_PREFIX,
            sign_expire_sec=SIGN_EXPIRE_SEC,
            infer_extra=INFER_EXTRA,
            stop_on_error=STOP_ON_ERROR,
        )
    except Exception as exc:
        print(f"失败: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
