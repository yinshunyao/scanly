#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Detail  : 调用缺陷推理 HTTP API：服务端本机图片路径检测（不上传）。
#           适用于 Go 服务（默认 37871）或 Python 服务的 POST /v1/predict。
#           改下方 __main__ 变量后在 IDE 运行。
#           IMAGE_DIR / IMAGE_PATHS 必须是「推理服务所在机器」上可读的绝对路径。

from __future__ import annotations

import json
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib import error, request

_TEST_DIR = Path(__file__).resolve().parent
_DEFECTS_DIR = _TEST_DIR.parent
_DEFAULT_SAMPLE = next(
    (
        p
        for p in sorted((_DEFECTS_DIR / "samples").glob("*.bmp"))
        if p.is_file()
    ),
    None,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_images_in_dir(
    image_dir: str | Path,
    *,
    recursive: bool = True,
    exts: set[str] | None = None,
) -> list[str]:
    """遍历目录下图片，返回排序后的绝对路径字符串列表。"""
    root = Path(image_dir).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"不是目录或不存在: {root}")
    allow = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in (exts or IMAGE_EXTS)}
    pattern = "**/*" if recursive else "*"
    out: list[str] = []
    for p in sorted(root.glob(pattern)):
        if p.is_file() and p.suffix.lower() in allow:
            out.append(str(p.resolve()))
    return out


def resolve_image_paths(
    *,
    image_dir: str = "",
    image_paths: list[str] | None = None,
    recursive: bool = True,
) -> list[str]:
    """优先 IMAGE_DIR 遍历；否则用 IMAGE_PATHS。两者都配时：目录结果 + 显式路径（去重保序）。"""
    paths: list[str] = []
    seen: set[str] = set()

    def _add(p: str) -> None:
        s = str(p).strip()
        if not s or s in seen:
            return
        seen.add(s)
        paths.append(s)

    if str(image_dir or "").strip():
        for p in list_images_in_dir(image_dir, recursive=recursive):
            _add(p)
    for p in image_paths or []:
        _add(p)
    return paths


def get_json(url: str, timeout: float = 30.0) -> tuple[int, dict[str, Any]]:
    req = request.Request(url, method="GET")
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            status = int(resp.status)
    except error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        status = int(exc.code)
    except error.URLError as exc:
        raise RuntimeError(f"无法连接服务 {url}: {exc}") from exc
    parsed: dict[str, Any] = json.loads(raw) if raw else {}
    return status, parsed


def post_json(
    url: str,
    body: Any,
    *,
    timeout: float = 180.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json; charset=utf-8"},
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
        raise RuntimeError(f"无法连接服务 {url}: {exc}") from exc
    parsed: dict[str, Any] = json.loads(raw) if raw else {}
    return status, parsed


def assert_predict_ok(
    status: int,
    payload: dict[str, Any],
    *,
    expect_cameras: list[str],
    expect_counts: list[int],
) -> None:
    if status != 200:
        raise AssertionError(f"HTTP 非 200: {status}, body={payload}")
    if int(payload.get("code", -1)) != 0:
        raise AssertionError(f"业务失败 code={payload.get('code')} msg={payload.get('msg')}")
    results = payload.get("results")
    if not isinstance(results, list) or len(results) != len(expect_cameras):
        raise AssertionError(
            f"results 相机数不符: got={len(results) if isinstance(results, list) else results}, "
            f"expect={len(expect_cameras)}"
        )
    for i, (cam, n_img) in enumerate(zip(expect_cameras, expect_counts)):
        slot = results[i]
        if slot.get("camera") != cam:
            raise AssertionError(f"results[{i}].camera={slot.get('camera')!r}, expect={cam!r}")
        defects = slot.get("defects")
        if not isinstance(defects, list) or len(defects) != n_img:
            raise AssertionError(
                f"results[{i}].defects 长度不符: got={len(defects) if isinstance(defects, list) else defects}, "
                f"expect={n_img}"
            )
        for j, items in enumerate(defects):
            if not isinstance(items, list):
                raise AssertionError(f"defects[{j}] 应为列表，got={type(items)}")


def run_path_detect(
    *,
    base_url: str,
    cameras: list[dict[str, Any]],
    infer_type: str = "",
    check_ready: bool = True,
    check_local_files: bool = False,
    print_full_json: bool = True,
    print_pass_line: bool = True,
) -> dict[str, Any]:
    """cameras: [{"camera": "ch1", "images": ["/server/path/a.jpg"]}, ...]"""
    base = base_url.rstrip("/")
    if not cameras:
        raise ValueError("cameras 不能为空")

    expect_cameras: list[str] = []
    expect_counts: list[int] = []
    for cam in cameras:
        name = str(cam.get("camera") or "").strip()
        images = [str(p).strip() for p in (cam.get("images") or []) if str(p).strip()]
        if not name:
            raise ValueError("camera 不能为空")
        if not images:
            raise ValueError(f"相机 {name} 的 images 不能为空")
        expect_cameras.append(name)
        expect_counts.append(len(images))
        if check_local_files:
            for p in images:
                if not Path(p).is_file():
                    raise FileNotFoundError(f"本机找不到图片（仅当测试机=服务机时检查）: {p}")

    if check_ready:
        health_status, health = get_json(f"{base}/health/ready")
        print("health:", health_status, health)
        if health_status != 200 or not health.get("ready"):
            raise RuntimeError(
                f"服务未就绪（HTTP {health_status}）：{health.get('msg') or health}"
            )

    body: dict[str, Any] = {"cameras": cameras}
    if str(infer_type or "").strip():
        body["infer_type"] = str(infer_type).strip()

    status, payload = post_json(f"{base}/v1/predict", body)
    if print_pass_line:
        print("predict HTTP", status)
    if print_full_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))

    assert_predict_ok(
        status,
        payload,
        expect_cameras=expect_cameras,
        expect_counts=expect_counts,
    )

    n_def = sum(
        len(items)
        for cam in (payload.get("results") or [])
        for items in (cam.get("defects") or [])
    )
    if print_pass_line:
        print(
            f"通过: infer_type={payload.get('infer_type')}, "
            f"images={sum(expect_counts)}, defects={n_def}, "
            f"elapsed_ms={payload.get('elapsed_ms')}"
        )
    return payload


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """pct in [0, 100]; sorted_vals non-empty."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def print_perf_summary(
    *,
    image_count: int,
    batch_sizes: list[int],
    elapsed_ms_list: list[float],
    defect_count: int,
    warmup_batches: int = 0,
    title: str = "性能统计（服务端 elapsed_ms）",
    wall_s: float | None = None,
    concurrency: int = 1,
) -> None:
    """打印可读性能汇总。

    吞吐 FPS 一律按「整机」口径：墙钟内完成的总张数 / 墙钟秒数。
    单路 mean(elapsed_ms) 只报时延，不再当成整机 FPS。
    """
    n_batch = len(elapsed_ms_list)
    warm = max(0, min(int(warmup_batches), max(0, n_batch - 1)))
    steady = elapsed_ms_list[warm:] if warm < n_batch else list(elapsed_ms_list)
    steady_sizes = batch_sizes[warm:] if warm < n_batch else list(batch_sizes)
    if not steady:
        print("性能统计: 无有效耗时样本")
        return

    workers = max(1, int(concurrency))
    sorted_ms = sorted(steady)
    mean_ms = statistics.mean(steady)
    med_ms = statistics.median(steady)
    p90 = _percentile(sorted_ms, 90)
    p95 = _percentile(sorted_ms, 95)
    total_ms = sum(elapsed_ms_list)
    steady_ms = sum(steady)
    steady_imgs = sum(steady_sizes) or len(steady)
    per_img = steady_ms / steady_imgs
    # 单路折合：仅反映平均时延，不是整机吞吐
    single_fps = 1000.0 / per_img if per_img > 0 else 0.0
    # 整机吞吐：墙钟内完成的全部图片（含并发重叠）
    whole_fps = None
    if wall_s is not None and wall_s > 0 and image_count > 0:
        whole_fps = image_count / wall_s

    print()
    print(f"======== {title} ========")
    print(f"图片总数        {image_count}")
    print(f"请求批次数      {n_batch}（每批张数: {batch_sizes[0] if batch_sizes else '-'}）")
    print(f"并发数          {workers}")
    print(f"检出缺陷框合计  {defect_count}")
    print(f"elapsed 合计    {total_ms:.1f} ms（各请求相加，并发时会重叠，≠墙钟）")
    if wall_s is not None:
        print(f"墙钟耗时        {wall_s:.1f} s")
    if warm > 0:
        print(f"warmup 剔除    前 {warm} 批不计入 mean/p50（预热 ORT/CUDA）")
        print(f"稳态样本        {len(steady)} 批 / {steady_imgs} 张")
    print("-------- 稳态时延（ms/批，单请求）--------")
    print(f"mean            {mean_ms:.1f}")
    print(f"p50 (median)    {med_ms:.1f}")
    print(f"p90             {p90:.1f}")
    print(f"p95             {p95:.1f}")
    print(f"min / max       {min(steady):.1f} / {max(steady):.1f}")
    print("-------- 整机吞吐 / 单路参考 --------")
    print(f"单请求 ms/图    {per_img:.1f}")
    if whole_fps is not None:
        print(f"整机 FPS        {whole_fps:.2f}  ← 总张数/墙钟（含并发，整机口径）")
        print(f"整机 ms/图      {1000.0 / whole_fps:.1f}  ← 墙钟折合")
    print(f"单路折合 FPS    {single_fps:.2f}  ← 仅 1000/mean(elapsed)，非整机")
    print("说明: elapsed_ms = 单次 /v1/predict；整机 FPS 用墙钟统计整机吞吐。")
    print("==========================================")


def run_path_detect_batches(
    *,
    base_url: str,
    image_paths: list[str],
    camera: str = "ch1",
    infer_type: str = "",
    batch_size: int = 0,
    check_ready: bool = True,
    check_local_files: bool = False,
    print_full_json: bool = False,
    print_each_batch: bool = True,
    warmup_batches: int = 1,
    loop_count: int = 1,
    report_every_images: int = 100,
    concurrency: int = 1,
) -> list[dict[str, Any]]:
    """按批调用；可循环多轮、多线程并发做长稳压测。

    loop_count: 整目录重复次数（默认 1）。
    report_every_images: 每累计处理这么多「张」打印一次阶段性指标；0=仅结束时打印。
    concurrency: 同时在飞的 HTTP 请求数（线程池）；1=串行。
    """
    if not image_paths:
        raise ValueError("image_paths 不能为空")
    loops = max(1, int(loop_count))
    size = len(image_paths) if batch_size <= 0 else max(1, int(batch_size))
    report_every = max(0, int(report_every_images))
    workers = max(1, int(concurrency))

    jobs: list[tuple[int, int, list[str]]] = []
    for loop_i in range(loops):
        for i in range(0, len(image_paths), size):
            chunk = image_paths[i : i + size]
            jobs.append((loop_i, i // size, chunk))

    base = base_url.rstrip("/")
    if check_ready:
        health_status, health = get_json(f"{base}/health/ready")
        print("health:", health_status, health)
        if health_status != 200 or not health.get("ready"):
            raise RuntimeError(
                f"服务未就绪（HTTP {health_status}）：{health.get('msg') or health}"
            )
    if check_local_files:
        missing = [p for p in image_paths if not Path(p).is_file()]
        if missing:
            raise FileNotFoundError(
                f"本机找不到图片（仅当测试机=服务机时检查）: {missing[0]}"
                + (f" 等 {len(missing)} 个" if len(missing) > 1 else "")
            )

    lock = threading.Lock()
    last_payload: dict[str, Any] | None = None
    batch_sizes: list[int] = []
    elapsed_list: list[float] = []
    total_def = 0
    images_done = 0
    next_report_at = report_every if report_every > 0 else None
    errors: list[str] = []
    t_wall0 = time.perf_counter()

    print(
        f"长稳压测: 目录 {len(image_paths)} 张 × {loops} 轮 = "
        f"{len(image_paths) * loops} 张，batch_size={size}, "
        f"concurrency={workers}, 请求数={len(jobs)}, "
        f"每 {report_every or '∞'} 张打印指标"
    )

    def _one(job: tuple[int, int, list[str]]) -> dict[str, Any]:
        loop_i, batch_i, chunk = job
        if print_each_batch:
            print(
                f"--- loop {loop_i + 1}/{loops} batch {batch_i + 1}: "
                f"{len(chunk)} images "
                f"[{Path(chunk[0]).name} … {Path(chunk[-1]).name}] ---"
            )
        return run_path_detect(
            base_url=base_url,
            cameras=[{"camera": camera, "images": chunk}],
            infer_type=infer_type,
            check_ready=False,
            check_local_files=False,
            print_full_json=print_full_json,
            print_pass_line=print_each_batch,
        )

    def _record(payload: dict[str, Any], n_img: int) -> None:
        nonlocal last_payload, total_def, images_done, next_report_at
        last_payload = payload
        batch_sizes.append(n_img)
        total_def += sum(
            len(items)
            for cam in (payload.get("results") or [])
            for items in (cam.get("defects") or [])
        )
        try:
            elapsed_list.append(float(payload.get("elapsed_ms") or 0))
        except (TypeError, ValueError):
            elapsed_list.append(0.0)
        images_done += n_img
        if next_report_at is not None and images_done >= next_report_at:
            wall = time.perf_counter() - t_wall0
            print_perf_summary(
                image_count=images_done,
                batch_sizes=list(batch_sizes),
                elapsed_ms_list=list(elapsed_list),
                defect_count=total_def,
                warmup_batches=warmup_batches,
                title=f"阶段性 @{images_done} 张 (concurrency={workers})",
                wall_s=wall,
                concurrency=workers,
            )
            while next_report_at is not None and images_done >= next_report_at:
                next_report_at += report_every

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_one, job): job for job in jobs}
        for fut in as_completed(futures):
            job = futures[fut]
            try:
                payload = fut.result()
            except Exception as exc:
                with lock:
                    errors.append(f"{Path(job[2][0]).name}: {exc}")
                continue
            with lock:
                _record(payload, len(job[2]))


    if errors:
        preview = "; ".join(errors[:5])
        more = f" …共{len(errors)}个" if len(errors) > 5 else ""
        raise RuntimeError(f"并发请求有失败: {preview}{more}")

    wall = time.perf_counter() - t_wall0
    print_perf_summary(
        image_count=images_done,
        batch_sizes=batch_sizes,
        elapsed_ms_list=elapsed_list,
        defect_count=total_def,
        warmup_batches=warmup_batches,
        title=f"最终性能统计（长稳, concurrency={workers}）",
        wall_s=wall,
        concurrency=workers,
    )
    return [last_payload] if last_payload is not None else []


if __name__ == "__main__":
    # Go 默认 37871（v3.3.24 RT-DETR detect）；Python 服务为 37870
    BASE_URL = "http://127.0.0.1:37871"
    INFER_TYPE = "detect"  # RT-DETRv2 / 轴对齐检测；obb 仅 YOLO-OBB
    CAMERA = "ch1"
    # 目录优先：自动遍历下所有图片（服务机可读绝对路径）
    # Windows 示例：r"D:\data\test_images"
    # IMAGE_DIR = r"D:\data\test_images"
    IMAGE_DIR = r"D:\gc"
    IMAGE_DIR_RECURSIVE = True  # False=只扫一层
    # 单文件列表（IMAGE_DIR 为空时用；也可与目录合并）
    IMAGE_PATHS: list[str] = [
        # r"D:\data\sample.jpg",
    ]
    # 多相机手写时设 CAMERAS，忽略 IMAGE_DIR / IMAGE_PATHS
    # CAMERAS = [
    #     {"camera": "ch1", "images": [r"D:\data\a.jpg"]},
    #     {"camera": "ch2", "images": [r"D:\data\b.jpg"]},
    # ]
    CAMERAS: list[dict[str, Any]] | None = None
    # 每批张数；0=目录内一次请求全部（图多时建议 1～8）
    BATCH_SIZE = 1
    # 整目录循环次数（长稳压测）；总张数 = 目录张数 × LOOP_COUNT
    LOOP_COUNT = 1000
    # 同时在飞的 HTTP 请求数（线程）；1=串行，3=三路并发压测
    CONCURRENCY = 3
    # 每累计处理多少张打印一次阶段性 mean/p50/FPS；0=仅结束时打印
    REPORT_EVERY_IMAGES = 100
    # 性能统计时剔除前 N 批（ORT/CUDA 预热）；0=全部计入
    WARMUP_BATCHES = 1
    # 长稳时默认不刷每批日志，只打阶段性汇总；调试可 True
    PRINT_EACH_BATCH = False
    PRINT_FULL_JSON = False  # 目录批跑默认只打摘要；单张调试可 True
    CHECK_READY = True
    # 同机（2080Ti 本机打本机 Go）设 True，方便先检查路径
    CHECK_LOCAL_FILES = True

    try:
        if CAMERAS is not None:
            run_path_detect(
                base_url=BASE_URL,
                cameras=CAMERAS,
                infer_type=INFER_TYPE,
                check_ready=CHECK_READY,
                check_local_files=CHECK_LOCAL_FILES,
                print_full_json=PRINT_FULL_JSON,
            )
        else:
            paths = resolve_image_paths(
                image_dir=IMAGE_DIR,
                image_paths=IMAGE_PATHS,
                recursive=IMAGE_DIR_RECURSIVE,
            )
            if not paths:
                raise SystemExit(
                    "未找到图片。请配置 IMAGE_DIR 或 IMAGE_PATHS（服务端绝对路径），"
                    f"或把样张放到 {_DEFECTS_DIR / 'samples'}"
                )
            print(
                f"待测图片 {len(paths)} 张"
                + (f"（目录 {IMAGE_DIR}）" if str(IMAGE_DIR).strip() else "")
                + f"，循环 {LOOP_COUNT} 轮 → 合计 {len(paths) * max(1, LOOP_COUNT)} 张"
                + f"，concurrency={CONCURRENCY}"
            )
            run_path_detect_batches(
                base_url=BASE_URL,
                image_paths=paths,
                camera=CAMERA,
                infer_type=INFER_TYPE,
                batch_size=BATCH_SIZE,
                check_ready=CHECK_READY,
                check_local_files=CHECK_LOCAL_FILES,
                print_full_json=PRINT_FULL_JSON,
                print_each_batch=PRINT_EACH_BATCH,
                warmup_batches=WARMUP_BATCHES,
                loop_count=LOOP_COUNT,
                report_every_images=REPORT_EVERY_IMAGES,
                concurrency=CONCURRENCY,
            )
    except Exception as exc:
        print(f"失败: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
