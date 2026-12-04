#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Detail  : 瑞芯微 RK3588 缺陷推理 HTTP 上传性能测试 + 画框图。
#           默认局域网 http://192.168.2.123:39000 ，测试集 glueSeam&tackless。
#           改下方 __main__ 变量后在 IDE 运行（建议用带 Pillow 的解释器）。

from __future__ import annotations

import json
import mimetypes
import statistics
import sys
import time
from pathlib import Path
from typing import Any
from urllib import error, request
from uuid import uuid4

_TEST_DIR = Path(__file__).resolve().parent
_SCANLY_DIR = _TEST_DIR.parent.parent
_DEFAULT_IMAGE_DIR = (
    _SCANLY_DIR / "样本数据" / "测试" / "glueSeam&tackless" / "images"
)
_DEFAULT_OUT_DIR = _TEST_DIR / "output" / "rk3588_glueSeam_tackless"

# macOS 系统代理常把局域网 POST 打成 502；测试一律直连
_OPENER = request.build_opener(request.ProxyHandler({}))


def get_json(url: str, timeout: float = 30.0) -> tuple[int, dict[str, Any]]:
    req = request.Request(url, method="GET")
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            status = int(resp.status)
    except error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        status = int(exc.code)
    except error.URLError as exc:
        raise RuntimeError(f"无法连接服务 {url}: {exc}") from exc
    parsed: dict[str, Any] = json.loads(raw) if raw else {}
    return status, parsed


def post_multipart_upload(
    url: str,
    files: list[Path],
    *,
    camera: str = "ch1",
    timeout: float = 180.0,
) -> tuple[int, dict[str, Any], float]:
    """返回 (http_status, payload, client_elapsed_ms)。"""
    boundary = f"----scanly{uuid4().hex}"
    parts: list[bytes] = []

    def add_field(name: str, value: str) -> None:
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n"
            ).encode("utf-8")
        )

    add_field("camera", camera)
    for path in files:
        mime = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        header = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="files"; filename="{path.name}"\r\n'
            f"Content-Type: {mime}\r\n\r\n"
        ).encode("utf-8")
        parts.append(header + path.read_bytes() + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)
    req = request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            status = int(resp.status)
    except error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        status = int(exc.code)
    except error.URLError as exc:
        raise RuntimeError(f"无法连接服务 {url}: {exc}") from exc
    client_ms = (time.perf_counter() - t0) * 1000.0
    parsed: dict[str, Any] = json.loads(raw) if raw else {}
    return status, parsed, client_ms


def _obb_points(item: dict[str, Any]) -> list[tuple[int, int]] | None:
    raw = (item.get("obb") or {}).get("points")
    if not isinstance(raw, list) or len(raw) < 4:
        return None
    pts: list[tuple[int, int]] = []
    for p in raw[:4]:
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            pts.append((int(p[0]), int(p[1])))
    return pts if len(pts) == 4 else None


def draw_defects(image_path: Path, defects: list[dict[str, Any]], out_path: Path) -> None:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:
        raise RuntimeError(
            "画图需要 Pillow。请用带 PIL 的解释器运行（如 miniconda / yolo11）。"
        ) from exc

    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/PingFang.ttc", 18)
    except Exception:
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 18)
        except Exception:
            font = ImageFont.load_default()

    for item in defects:
        color = (220, 40, 40) if item.get("ng") else (40, 160, 70)
        loc = item.get("location") or {}
        x1 = int(loc.get("left") or 0)
        y1 = int(loc.get("top") or 0)
        x2 = x1 + int(loc.get("width") or 0)
        y2 = y1 + int(loc.get("height") or 0)
        pts = _obb_points(item)
        if pts is not None:
            draw.line(pts + [pts[0]], fill=color, width=2)
            tx, ty = pts[0]
        else:
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
            tx, ty = x1, y1
        title = str(item.get("cn_name") or item.get("name") or "")
        label = f"{title} {float(item.get('score') or 0):.2f}"
        try:
            if hasattr(font, "getbbox"):
                lb = font.getbbox(label)
                tw, th = max(lb[2] - lb[0], 40), max(lb[3] + 2, 18)
            else:
                tw, th = max(10 * len(label), 40), 18
        except Exception:
            tw, th = max(10 * len(label), 40), 18
        ty = max(ty - th - 2, 0)
        draw.rectangle([tx, ty, tx + tw + 6, ty + th + 4], fill=color)
        draw.text((tx + 2, ty + 1), label, fill=(255, 255, 255), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, quality=92)


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return float(sorted_vals[f])
    return float(sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f))


def summarize_ms(values: list[float]) -> dict[str, float]:
    if not values:
        return {"n": 0, "mean": 0, "median": 0, "p95": 0, "min": 0, "max": 0}
    s = sorted(values)
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 2),
        "median": round(statistics.median(values), 2),
        "p95": round(_percentile(s, 95), 2),
        "min": round(min(values), 2),
        "max": round(max(values), 2),
    }


def list_images(image_dir: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted(
        p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in exts
    )


def run_bench(
    *,
    base_url: str,
    image_dir: Path,
    out_dir: Path,
    camera: str = "ch1",
    warmup: int = 1,
    limit: int = 0,
    draw: bool = True,
    check_ready: bool = True,
) -> dict[str, Any]:
    base = base_url.rstrip("/")
    images = list_images(image_dir)
    if not images:
        raise FileNotFoundError(f"测试集无图片: {image_dir}")
    if limit > 0:
        images = images[:limit]

    if check_ready:
        health_status, health = get_json(f"{base}/health/ready")
        print("health:", health_status, health)
        if health_status != 200 or not health.get("ready"):
            raise RuntimeError(
                f"服务未就绪（HTTP {health_status}）：{health.get('msg') or health}"
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = out_dir / "vis"
    if draw:
        vis_dir.mkdir(parents=True, exist_ok=True)

    warm_n = max(0, min(int(warmup), len(images)))
    if warm_n:
        print(f"warmup x{warm_n} ...")
        for img in images[:warm_n]:
            status, payload, client_ms = post_multipart_upload(
                f"{base}/v1/predict/upload", [img], camera=camera
            )
            print(
                f"  warm {img.name}: HTTP {status} "
                f"client_ms={client_ms:.1f} server_ms={payload.get('elapsed_ms')}"
            )

    rows: list[dict[str, Any]] = []
    client_ms_list: list[float] = []
    server_ms_list: list[float] = []
    upload_url = f"{base}/v1/predict/upload"

    print(f"bench {len(images)} images -> {out_dir}")
    for i, img in enumerate(images, 1):
        status, payload, client_ms = post_multipart_upload(
            upload_url, [img], camera=camera
        )
        if status != 200 or int(payload.get("code", -1)) != 0:
            raise RuntimeError(
                f"推理失败 {img.name}: HTTP {status} payload={payload}"
            )
        results = payload.get("results") or []
        defects: list[dict[str, Any]] = []
        if results:
            slots = results[0].get("defects") or []
            if slots and isinstance(slots[0], list):
                defects = [d for d in slots[0] if isinstance(d, dict)]

        server_ms = float(payload.get("elapsed_ms") or 0.0)
        client_ms_list.append(float(client_ms))
        server_ms_list.append(server_ms)

        vis_name = ""
        if draw:
            vis_path = vis_dir / f"{img.stem}_pred.jpg"
            draw_defects(img, defects, vis_path)
            vis_name = str(vis_path.relative_to(out_dir))

        row = {
            "index": i,
            "image": img.name,
            "http_status": status,
            "n_dets": len(defects),
            "names": [str(d.get("name") or "") for d in defects],
            "client_ms": round(client_ms, 2),
            "server_elapsed_ms": round(server_ms, 2),
            "vis": vis_name,
        }
        rows.append(row)
        print(
            f"[{i}/{len(images)}] {img.name}: dets={len(defects)} "
            f"client={client_ms:.1f}ms server={server_ms:.1f}ms"
        )

    summary = {
        "base_url": base,
        "image_dir": str(image_dir),
        "out_dir": str(out_dir),
        "camera": camera,
        "warmup": warm_n,
        "n_images": len(rows),
        "total_dets": sum(r["n_dets"] for r in rows),
        "client_ms": summarize_ms(client_ms_list),
        "server_elapsed_ms": summarize_ms(server_ms_list),
        "rows": rows,
    }

    json_path = out_dir / "perf_summary.json"
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# RK3588 上传推理性能测试",
        "",
        f"- 服务: `{base}`",
        f"- 测试集: `{image_dir}`",
        f"- 图片数: {summary['n_images']}（warmup={warm_n}）",
        f"- 总检出框: {summary['total_dets']}",
        "",
        "## 耗时（ms）",
        "",
        "| 口径 | n | mean | median | p95 | min | max |",
        "|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, title in (
        ("client_ms", "客户端往返（含上传）"),
        ("server_elapsed_ms", "服务端 elapsed_ms"),
    ):
        s = summary[key]
        md_lines.append(
            f"| {title} | {s['n']} | {s['mean']} | {s['median']} | "
            f"{s['p95']} | {s['min']} | {s['max']} |"
        )
    md_lines.extend(["", "## 逐图", "", "| # | 图 | 框数 | client_ms | server_ms | 可视化 |", "|---:|:---|---:|---:|---:|:---|"])
    for r in rows:
        md_lines.append(
            f"| {r['index']} | `{r['image']}` | {r['n_dets']} | "
            f"{r['client_ms']} | {r['server_elapsed_ms']} | `{r['vis']}` |"
        )
    md_path = out_dir / "perf_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n=== summary ===")
    print("client_ms:", summary["client_ms"])
    print("server_elapsed_ms:", summary["server_elapsed_ms"])
    print("wrote:", json_path)
    print("wrote:", md_path)
    if draw:
        print("vis:", vis_dir)
    return summary


if __name__ == "__main__":
    BASE_URL = "http://192.168.2.123:39000"  # 局域网；公网可改 8.137.33.38:49001
    IMAGE_DIR = str(_DEFAULT_IMAGE_DIR)
    OUT_DIR = str(_DEFAULT_OUT_DIR)
    CAMERA = "ch1"
    WARMUP = 1  # 计时前预热张数（不计入 summary）
    LIMIT = 0  # 0=全部；调试可改小
    DRAW = True
    CHECK_READY = True

    try:
        run_bench(
            base_url=BASE_URL,
            image_dir=Path(IMAGE_DIR),
            out_dir=Path(OUT_DIR),
            camera=CAMERA,
            warmup=WARMUP,
            limit=LIMIT,
            draw=DRAW,
            check_ready=CHECK_READY,
        )
    except Exception as exc:
        print(f"失败: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
