#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Detail  : 封边缺陷统一推理：YOLO 检测 + 方案启停/置信度/覆膜过滤 + NG/贴标/排出判定。

from __future__ import annotations

import logging
import threading
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from labels import cn_name_of
from scheme import (
    effective_confidence,
    judge_box,
    load_json,
    merge_scheme,
    reported_names_from_dets,
    save_json,
    scheme_public_view,
    scheme_storage_dict,
)

logger = logging.getLogger(__name__)

_PREDICT_DIR = Path(__file__).resolve().parent
DEFAULT_PREDICT_JSON = _PREDICT_DIR / "config" / "predict.json"
DEFAULT_SCHEME_JSON = _PREDICT_DIR / "config" / "scheme.json"
DEFAULT_MODELS_DIR = _PREDICT_DIR / "models"


def resolve_model_path(raw: str | Path | None) -> str:
    """
    解析模型路径：空串保持空；绝对路径原样；相对路径相对 models/。
    例：cam2-0819.pt → <predict>/models/cam2-0819.pt
    """
    text = str(raw or "").strip()
    if not text:
        return ""
    path = Path(text).expanduser()
    if path.is_absolute():
        return str(path)
    return str((DEFAULT_MODELS_DIR / path).resolve())


def xyxy_to_obb(gx1: float, gy1: float, gx2: float, gy2: float) -> dict[str, Any]:
    """轴对齐框视为 angle=0 的特殊 OBB（tl,tr,br,bl）。"""
    left = float(min(gx1, gx2))
    right = float(max(gx1, gx2))
    top = float(min(gy1, gy2))
    bottom = float(max(gy1, gy2))
    width = max(right - left, 0.0)
    height = max(bottom - top, 0.0)
    return {
        "points": [
            [int(round(left)), int(round(top))],
            [int(round(right)), int(round(top))],
            [int(round(right)), int(round(bottom))],
            [int(round(left)), int(round(bottom))],
        ],
        "cx": round((left + right) / 2.0, 2),
        "cy": round((top + bottom) / 2.0, 2),
        "width": round(width, 2),
        "height": round(height, 2),
        "angle": 0.0,
    }

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:  # pragma: no cover
    Image = None
    ImageDraw = None
    ImageFont = None


def load_image_bgr(path: str | Path) -> np.ndarray:
    p = Path(str(path))
    if not p.is_file():
        raise ValueError(f"图片不存在: {p}")
    data = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise ValueError(f"无法解码图片: {p}")
    return img


def _axis_starts(size: int, clip: int, overlap: int) -> list[int]:
    if clip <= 0 or size <= clip:
        return [0]
    step = max(int(clip) - int(overlap), 1)
    last = size - clip
    starts = list(range(0, last + 1, step))
    if starts[-1] != last:
        starts.append(last)
    return starts


def iter_tiles(
    height: int, width: int, clip_size: int, overlap_size: int
) -> list[tuple[int, int, int, int]]:
    if clip_size <= 0:
        return [(0, 0, width, height)]
    tiles: list[tuple[int, int, int, int]] = []
    clip_w = min(int(clip_size), width)
    clip_h = min(int(clip_size), height)
    for y0 in _axis_starts(height, clip_h, overlap_size):
        for x0 in _axis_starts(width, clip_w, overlap_size):
            tiles.append((x0, y0, x0 + clip_w, y0 + clip_h))
    return tiles


def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _ios_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over Smaller-area: 小框被大框套住的比例。用于去掉同位置重复小框。"""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    smaller = min(area_a, area_b)
    return float(inter / smaller) if smaller > 0 else 0.0


def _as_float_list(value: Any) -> list[float]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        out: list[float] = []
        for item in value:
            if isinstance(item, (list, tuple)):
                out.extend(float(x) for x in item)
            else:
                out.append(float(item))
        return out
    return [float(value)]


def _parse_detect_pred(
    pred: Any, names: dict[int, str], ox: int, oy: int
) -> list[dict[str, Any]]:
    boxes = getattr(pred, "boxes", None)
    if boxes is None:
        return []
    out: list[dict[str, Any]] = []
    for box in boxes:
        xyxy = _as_float_list(box.xyxy[0])
        if len(xyxy) < 4:
            continue
        cls_id = int(box.cls[0])
        gx1 = float(xyxy[0]) + ox
        gy1 = float(xyxy[1]) + oy
        gx2 = float(xyxy[2]) + ox
        gy2 = float(xyxy[3]) + oy
        out.append(
            {
                "name": names.get(cls_id, str(cls_id)),
                "score": float(box.conf[0]),
                "xyxy": [gx1, gy1, gx2, gy2],
                # bbox 当作特殊 OBB（angle=0）统一输出
                "obb": xyxy_to_obb(gx1, gy1, gx2, gy2),
            }
        )
    return out


def _parse_obb_pred(
    pred: Any, names: dict[int, str], ox: int, oy: int
) -> list[dict[str, Any]]:
    obbs = getattr(pred, "obb", None)
    if obbs is None:
        return []
    out: list[dict[str, Any]] = []
    for box in obbs:
        cls_id = int(box.cls[0])
        score = float(box.conf[0])
        xyxy = _as_float_list(getattr(box, "xyxy")[0])
        corners = _as_float_list(getattr(box, "xyxyxyxy")[0])
        if len(corners) < 8:
            continue
        pts = []
        xs: list[float] = []
        ys: list[float] = []
        for i in range(0, 8, 2):
            px = float(corners[i]) + ox
            py = float(corners[i + 1]) + oy
            pts.append([int(round(px)), int(round(py))])
            xs.append(px)
            ys.append(py)
        if len(xyxy) >= 4:
            gx1, gy1, gx2, gy2 = (
                float(xyxy[0]) + ox,
                float(xyxy[1]) + oy,
                float(xyxy[2]) + ox,
                float(xyxy[3]) + oy,
            )
        else:
            gx1, gx2 = min(xs), max(xs)
            gy1, gy2 = min(ys), max(ys)
        xywhr = _as_float_list(getattr(box, "xywhr")[0])
        cx = float(xywhr[0]) + ox if len(xywhr) >= 5 else (gx1 + gx2) / 2.0
        cy = float(xywhr[1]) + oy if len(xywhr) >= 5 else (gy1 + gy2) / 2.0
        bw = float(xywhr[2]) if len(xywhr) >= 5 else max(gx2 - gx1, 0.0)
        bh = float(xywhr[3]) if len(xywhr) >= 5 else max(gy2 - gy1, 0.0)
        angle = float(xywhr[4]) if len(xywhr) >= 5 else 0.0
        out.append(
            {
                "name": names.get(cls_id, str(cls_id)),
                "score": score,
                "xyxy": [gx1, gy1, gx2, gy2],
                "obb": {
                    "points": pts,
                    "cx": round(cx, 2),
                    "cy": round(cy, 2),
                    "width": round(bw, 2),
                    "height": round(bh, 2),
                    "angle": round(angle, 6),
                },
            }
        )
    return out


def _xyxy_intersection(
    a: np.ndarray | list[float], b: np.ndarray | list[float]
) -> list[float] | None:
    """两框轴对齐交集；无交叠返回 None。"""
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _merge_nms_survivor(survivor: dict[str, Any], other: dict[str, Any]) -> None:
    """同类 IoU/IoS 合并：置信度取 max；几何取两框交集（IoU 区域）。"""
    s_score = float(survivor.get("score") or 0.0)
    o_score = float(other.get("score") or 0.0)
    survivor["score"] = max(s_score, o_score)
    s_xyxy = survivor.get("xyxy")
    o_xyxy = other.get("xyxy")
    if not (
        isinstance(s_xyxy, (list, tuple))
        and isinstance(o_xyxy, (list, tuple))
        and len(s_xyxy) >= 4
        and len(o_xyxy) >= 4
    ):
        return
    inter = _xyxy_intersection(s_xyxy, o_xyxy)
    if inter is None:
        return
    gx1, gy1, gx2, gy2 = inter
    survivor["xyxy"] = [gx1, gy1, gx2, gy2]
    survivor["obb"] = xyxy_to_obb(gx1, gy1, gx2, gy2)


def nms_boxes(
    boxes: list[dict[str, Any]],
    iou_thresh: float,
    *,
    ior_same: float | None = None,
) -> list[dict[str, Any]]:
    """同类去重（合并，不是只删低分）：
    - IoU>=iou_thresh 或（可选）IoS>=ior_same 时并入幸存框
    - 置信度取两框较大值
    - 几何取两框交集（IoU 区域），不保留更大原框、也不在两原框里挑「更紧」的那个
    """
    if not boxes:
        return []
    work = [dict(b) for b in boxes]
    order = sorted(range(len(work)), key=lambda i: float(work[i]["score"]), reverse=True)
    keep: list[int] = []
    while order:
        i = order.pop(0)
        keep.append(i)
        remain = []
        ai = np.array(work[i]["xyxy"], dtype=float)
        for j in order:
            bj = np.array(work[j]["xyxy"], dtype=float)
            same = str(work[i]["name"]) == str(work[j]["name"])
            if not same:
                remain.append(j)
                continue
            iou_hit = _iou_xyxy(ai, bj) >= iou_thresh
            ios_hit = (
                ior_same is not None and _ios_xyxy(ai, bj) >= float(ior_same)
            )
            if iou_hit or ios_hit:
                _merge_nms_survivor(work[i], work[j])
                ai = np.array(work[i]["xyxy"], dtype=float)
                continue
            remain.append(j)
        order = remain
    return [work[i] for i in keep]


def _boxes_overlap(
    a: np.ndarray,
    b: np.ndarray,
    *,
    iou_thresh: float,
    ios_thresh: float,
) -> bool:
    if iou_thresh > 0 and _iou_xyxy(a, b) >= iou_thresh:
        return True
    if ios_thresh > 0 and _ios_xyxy(a, b) >= ios_thresh:
        return True
    return False


def suppress_boxes_by_class(
    boxes: list[dict[str, Any]],
    cfg: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """定向抑制：by 类框（score≥by_conf）与 suppress 类框 IoU/IoS 达阈时删 suppress。"""
    sbc = cfg or {}
    if not bool(sbc.get("enable")) or not boxes:
        return boxes
    rules = sbc.get("rules") or []
    drop: set[int] = set()
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        by_name = str(rule.get("by") or "")
        suppress_name = str(rule.get("suppress") or "")
        if not by_name or not suppress_name:
            continue
        iou_r = float(rule.get("iou") if rule.get("iou") is not None else 0.3)
        ios_r = float(rule.get("ios") if rule.get("ios") is not None else 0.65)
        by_conf = float(rule.get("by_conf") if rule.get("by_conf") is not None else 0.0)
        anchors = [
            boxes[i]
            for i in range(len(boxes))
            if str(boxes[i].get("name") or "") == by_name
            and float(boxes[i].get("score") or 0.0) >= by_conf
        ]
        if not anchors:
            continue
        for j, box in enumerate(boxes):
            if j in drop:
                continue
            if str(box.get("name") or "") != suppress_name:
                continue
            bj = np.array(box["xyxy"], dtype=float)
            for anc in anchors:
                ai = np.array(anc["xyxy"], dtype=float)
                if _boxes_overlap(ai, bj, iou_thresh=iou_r, ios_thresh=ios_r):
                    drop.add(j)
                    break
    if not drop:
        return boxes
    return [b for i, b in enumerate(boxes) if i not in drop]


def cross_class_suppress_boxes(
    boxes: list[dict[str, Any]],
    cfg: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """易混类对 WTA：仅 pairs 内异类重叠时留更高分；score_gap>0 时须分差达标才删。"""
    ccs = cfg or {}
    if not bool(ccs.get("enable")) or not boxes:
        return boxes
    iou_c = float(ccs.get("iou") if ccs.get("iou") is not None else 0.3)
    ios_c = float(ccs.get("ios") if ccs.get("ios") is not None else 0.65)
    score_gap = float(ccs.get("score_gap") if ccs.get("score_gap") is not None else 0.0)
    pair_set: set[frozenset[str]] = set()
    for pair in ccs.get("pairs") or []:
        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
            continue
        a, b = str(pair[0]), str(pair[1])
        if a and b and a != b:
            pair_set.add(frozenset((a, b)))
    if not pair_set:
        return boxes
    order = sorted(
        range(len(boxes)),
        key=lambda i: float(boxes[i].get("score") or 0.0),
        reverse=True,
    )
    keep: list[int] = []
    suppressed: set[int] = set()
    for i in order:
        if i in suppressed:
            continue
        keep.append(i)
        ai = np.array(boxes[i]["xyxy"], dtype=float)
        ni = str(boxes[i].get("name") or "")
        si = float(boxes[i].get("score") or 0.0)
        for j in order:
            if j == i or j in suppressed or j in keep:
                continue
            nj = str(boxes[j].get("name") or "")
            if frozenset((ni, nj)) not in pair_set:
                continue
            bj = np.array(boxes[j]["xyxy"], dtype=float)
            if not _boxes_overlap(ai, bj, iou_thresh=iou_c, ios_thresh=ios_c):
                continue
            sj = float(boxes[j].get("score") or 0.0)
            if score_gap > 0 and (si - sj) < score_gap:
                continue
            suppressed.add(j)
    return [boxes[i] for i in keep]


def apply_post_process_boxes(
    boxes: list[dict[str, Any]],
    post_cfg: dict[str, Any] | None = None,
    *,
    iou_thresh: float | None = None,
) -> list[dict[str, Any]]:
    """后处理：可选同类 NMS → suppress_by_class → cross_class_suppress。

    ``post_cfg`` 即 predict.json 的 ``post_process`` 对象。
    传入 ``iou_thresh`` 时先做同类 IoU/IoS NMS（``ior_same`` 读自 post_cfg）。
    """
    post = dict(post_cfg or {})
    out = list(boxes)
    if iou_thresh is not None:
        ior_raw = post.get("ior_same")
        ior_same = float(ior_raw) if ior_raw is not None else None
        out = nms_boxes(out, float(iou_thresh), ior_same=ior_same)
    out = suppress_boxes_by_class(out, post.get("suppress_by_class"))
    out = cross_class_suppress_boxes(out, post.get("cross_class_suppress"))
    return out


def crop_xyxy_bgr(
    image_bgr: np.ndarray,
    xyxy: list[float] | tuple[float, ...],
    *,
    pad_ratio: float = 0.05,
) -> np.ndarray | None:
    """按外接框裁剪；pad_ratio 相对短边外扩。失败返回 None。"""
    if image_bgr is None or image_bgr.size == 0:
        return None
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in xyxy[:4]]
    bw = max(x2 - x1, 1.0)
    bh = max(y2 - y1, 1.0)
    pad = max(min(bw, bh) * float(pad_ratio), 0.0)
    left = max(int(np.floor(x1 - pad)), 0)
    top = max(int(np.floor(y1 - pad)), 0)
    right = min(int(np.ceil(x2 + pad)), w)
    bottom = min(int(np.ceil(y2 + pad)), h)
    if right <= left or bottom <= top:
        return None
    crop = np.ascontiguousarray(image_bgr[top:bottom, left:right])
    return crop if crop.size else None


_BUNDLED_FONT = _PREDICT_DIR / "fonts" / "NotoSansSC-label.ttf"


_FONT_CMAP_CACHE: dict[str, set[int] | None] = {}


def _font_cmap(font: Any) -> set[int] | None:
    """读字体 cmap；.notdef 仍有 mask 宽度，缺字只能靠 cmap 判断。"""
    path = str(getattr(font, "path", "") or "")
    if not path:
        return None
    if path in _FONT_CMAP_CACHE:
        return _FONT_CMAP_CACHE[path]
    cmap: set[int] | None
    try:
        from fontTools.ttLib import TTFont

        index = int(getattr(font, "index", 0) or 0)
        tt = TTFont(path, fontNumber=index) if path.lower().endswith(".ttc") else TTFont(path)
        best = tt.getBestCmap() or {}
        cmap = {int(k) for k in best.keys()}
    except Exception:
        cmap = None
    _FONT_CMAP_CACHE[path] = cmap
    return cmap


def _can_draw_text(font: Any, text: str, *, size: int = 18) -> bool:
    """字体能否画出 text。优先 cmap；无 fontTools 时退回 bbox 启发式。"""
    if font is None or not text:
        return False
    cmap = _font_cmap(font)
    if cmap is not None:
        for ch in text:
            if ch.isspace():
                continue
            if ord(ch) not in cmap:
                return False
        return True
    try:
        if hasattr(font, "getbbox"):
            box = font.getbbox(text)
            return bool(box) and (box[2] - box[0]) >= max(len(text), 1) * max(
                int(size * 0.2), 2
            )
        return True
    except Exception:
        return False


def _resolve_cjk_font(size: int = 18) -> Any:
    """解析可绘制中文的字体。优先系统全量 CJK（含「其它」等），随包子集作离线后备。"""
    if ImageFont is None:
        return None

    candidates = [
        # Linux / Ubuntu：全量字形优先（随包子集缺「其/它」等会画成方框）
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
        "/usr/share/fonts/truetype/arphic/ukai.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        # 随包子集：离线/无系统字体时用；不含「其它」等字
        str(_BUNDLED_FONT),
        # macOS
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Supplemental/Songti.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        # Windows
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
    ]
    # 额外扫描常见目录，兼容 fonts-noto-cjk / fonts-wqy 包安装布局
    for root in (
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
        Path.home() / ".local/share/fonts",
    ):
        if not root.is_dir():
            continue
        for pattern in (
            "**/NotoSansCJK*Regular*.otf",
            "**/NotoSansCJK*Regular*.ttc",
            "**/NotoSansCJKsc*.otf",
            "**/wqy-microhei.*",
            "**/wqy-zenhei.*",
            "**/DroidSansFallback*.ttf",
        ):
            for hit in root.glob(pattern):
                text = str(hit)
                if text not in candidates:
                    candidates.append(text)
    # 须覆盖分类负类「其它」；仅测「短带胶缝」会误选缺字子集
    sample = "短带胶缝崩缺开胶其它"

    for path in candidates:
        if not Path(path).is_file():
            continue
        # .ttf/.otf 通常无 index；.ttc 尝试多个 face
        indexes = range(0, 8) if path.lower().endswith(".ttc") else (0,)
        for idx in indexes:
            try:
                font = ImageFont.truetype(path, size=size, index=int(idx))
            except OSError:
                break
            except Exception:
                continue
            if _can_draw_text(font, sample, size=size):
                logger.info("Gradio 画字字体: %s index=%s", path, idx)
                try:
                    font._scanly_cjk = True
                except Exception:
                    pass
                return font

    logger.warning(
        "未找到可用中文字体，结果图中文可能显示为方框；"
        "请安装 Noto Sans CJK / 微软雅黑 / 文泉驿等字体。"
        " Ubuntu 可: sudo apt install fonts-wqy-microhei fonts-noto-cjk"
    )
    return ImageFont.load_default() if ImageFont else None


_CJK_FONT_CACHE: dict[int, Any] = {}


def _cjk_font(size: int = 18) -> Any:
    font = _CJK_FONT_CACHE.get(size)
    if font is None:
        font = _resolve_cjk_font(size)
        _CJK_FONT_CACHE[size] = font
    return font


def draw_results(image_bgr: np.ndarray, results: list[dict[str, Any]]) -> np.ndarray:
    canvas = image_bgr.copy()
    if Image is None or ImageDraw is None:
        for item in results:
            color = (0, 0, 255) if item.get("ng") else (0, 180, 0)
            pts = _obb_points(item)
            if pts is not None:
                cv2.polylines(canvas, [pts], True, color, 2)
            else:
                loc = item.get("location") or {}
                x1 = int(loc.get("left") or 0)
                y1 = int(loc.get("top") or 0)
                x2 = x1 + int(loc.get("width") or 0)
                y2 = y1 + int(loc.get("height") or 0)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        return canvas

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    font = _cjk_font(18)
    for item in results:
        loc = item.get("location") or {}
        x1 = int(loc.get("left") or 0)
        y1 = int(loc.get("top") or 0)
        x2 = x1 + int(loc.get("width") or 0)
        y2 = y1 + int(loc.get("height") or 0)
        color = (220, 40, 40) if item.get("ng") else (40, 160, 70)
        pts = _obb_points(item)
        if pts is not None:
            seq = [tuple(int(v) for v in p) for p in pts.tolist()]
            draw.line(seq + [seq[0]], fill=color, width=2)
            tx, ty = seq[0]
        else:
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
            tx, ty = x1, y1
        cn = str(item.get("cn_name") or "")
        name = str(item.get("name") or "")
        cjk = bool(getattr(font, "_scanly_cjk", False))
        flags = []
        if item.get("ng"):
            flags.append("NG")
        if item.get("need_label"):
            flags.append("标" if cjk else "L")
        if item.get("need_discharge"):
            flags.append("排" if cjk else "D")
        # 中文缺字时改英文名，避免「其它」等落成方框
        title = (cn or name) if cjk else (name or cn)
        use_font = font
        if cjk and cn and not _can_draw_text(font, cn) and name:
            title = name
            if not _can_draw_text(font, title) and ImageFont is not None:
                use_font = ImageFont.load_default()
        label = f"{title} {float(item.get('score') or 0):.2f}"
        if flags:
            label = f"{label} [{'+'.join(flags)}]"
        # 按实际文字宽度铺底，避免中文标签被裁切
        try:
            if hasattr(use_font, "getbbox"):
                lb = use_font.getbbox(label)
                text_w = max(lb[2] - lb[0], 40)
                text_h = max(lb[3] + 2, 18)
            else:
                text_w = max(10 * len(label), 40)
                text_h = 18
        except Exception:
            text_w = max(10 * len(label), 40)
            text_h = 18
        ty = max(ty - text_h - 2, 0)
        draw.rectangle([tx, ty, tx + text_w + 6, ty + text_h + 4], fill=color)
        draw.text((tx + 2, ty + 1), label, fill=(255, 255, 255), font=use_font)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def _obb_points(item: dict[str, Any]) -> np.ndarray | None:
    raw = (item.get("obb") or {}).get("points")
    if not isinstance(raw, list) or len(raw) < 4:
        return None
    pts = []
    for p in raw[:4]:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            return None
        pts.append([int(p[0]), int(p[1])])
    return np.array(pts, dtype=np.int32)


def normalize_infer_type(raw: Any, *, default: str = "obb") -> str:
    if raw is None or str(raw).strip() == "":
        text = default
    else:
        text = str(raw).strip().lower()
    if text in {"obb", "oriented", "rotate", "rotated"}:
        return "obb"
    if text in {"detect", "det", "bbox"}:
        return "detect"
    raise ValueError(f"不支持的推理类型: {raw}")


def _parse_class_names(raw: Any) -> list[str]:
    if raw is None:
        return ["defect"]
    if isinstance(raw, str):
        text = raw.strip()
        return [text] if text else ["defect"]
    if isinstance(raw, (list, tuple)):
        names = [str(x).strip() for x in raw if str(x).strip()]
        return names or ["defect"]
    return ["defect"]


def _is_rtdetr_onnx_inputs(input_names: list[str]) -> bool:
    names = {str(n) for n in input_names}
    return "images" in names and "orig_target_sizes" in names


def probe_onnx_kind(model_path: str | Path) -> str:
    """返回 ``rtdetr`` 或 ``yolo``（其它 ONNX 默认按 YOLO/Ultralytics 尝试）。"""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(
            "加载 .onnx 需要 onnxruntime，请安装 scanly/defects/predict/requirements.txt"
        ) from exc
    sess = ort.InferenceSession(
        str(model_path), providers=["CPUExecutionProvider"]
    )
    names = [str(i.name) for i in sess.get_inputs()]
    if _is_rtdetr_onnx_inputs(names):
        return "rtdetr"
    return "yolo"


class RtdetrOnnxSession:
    """RT-DETRv2 导出 ONNX：images + orig_target_sizes → labels/boxes/scores。"""

    def __init__(
        self,
        model_path: str | Path,
        *,
        class_names: list[str],
        imgsz: int = 0,
        device: str | None = None,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "RT-DETRv2 ONNX 需要 onnxruntime，请安装 "
                "scanly/defects/predict/requirements.txt"
            ) from exc
        self.model_path = str(Path(model_path).resolve())
        self.names = {i: str(n) for i, n in enumerate(class_names)}
        self.device = str(device or "cpu")
        providers = ["CPUExecutionProvider"]
        avail = list(ort.get_available_providers())
        if self.device.startswith("cuda") and "CUDAExecutionProvider" in avail:
            idx = 0
            if ":" in self.device:
                try:
                    idx = int(self.device.split(":")[-1])
                except ValueError:
                    idx = 0
            providers = [
                ("CUDAExecutionProvider", {"device_id": idx}),
                "CPUExecutionProvider",
            ]
        elif self.device.startswith("cuda"):
            logger.warning(
                "RT-DETR ONNX 请求 CUDA 但无 CUDAExecutionProvider，回退 CPU: %s",
                avail,
            )
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            self.model_path, sess_options=so, providers=providers
        )
        inputs = {str(i.name): i for i in self.session.get_inputs()}
        if not _is_rtdetr_onnx_inputs(list(inputs)):
            raise ValueError(
                f"不是 RT-DETRv2 ONNX（需要 images + orig_target_sizes）: {self.model_path}"
            )
        self._image_name = "images"
        self._size_name = "orig_target_sizes"
        shape = inputs[self._image_name].shape
        side = 0
        if shape is not None and len(shape) >= 4:
            for dim in (shape[2], shape[3]):
                try:
                    side = int(dim)
                except (TypeError, ValueError):
                    side = 0
                if side > 0:
                    break
        cfg_imgsz = int(imgsz or 0)
        self.imgsz = cfg_imgsz if cfg_imgsz > 0 else (side if side > 0 else 1024)
        outs = [str(o.name) for o in self.session.get_outputs()]
        if all(n in outs for n in ("labels", "boxes", "scores")):
            self._out_names = ["labels", "boxes", "scores"]
        elif len(outs) >= 3:
            self._out_names = outs[:3]
        else:
            raise ValueError(f"RT-DETRv2 ONNX 输出异常: {outs}")
        logger.info(
            "加载 RT-DETRv2 ONNX: path=%s providers=%s imgsz=%s names=%s",
            self.model_path,
            self.session.get_providers(),
            self.imgsz,
            self.names,
        )

    def _preprocess(self, image_bgr: np.ndarray) -> np.ndarray:
        work = image_bgr
        if work.ndim == 2:
            work = cv2.cvtColor(work, cv2.COLOR_GRAY2BGR)
        elif work.ndim == 3 and work.shape[2] == 1:
            work = cv2.cvtColor(work[:, :, 0], cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)
        side = max(1, int(self.imgsz))
        if rgb.shape[0] != side or rgb.shape[1] != side:
            rgb = cv2.resize(rgb, (side, side), interpolation=cv2.INTER_LINEAR)
        ten = np.ascontiguousarray(rgb).transpose(2, 0, 1).astype(np.float32) / 255.0
        return ten[None, ...]

    def predict_tile(
        self, tile_bgr: np.ndarray, *, conf: float, ox: int, oy: int
    ) -> list[dict[str, Any]]:
        h, w = tile_bgr.shape[:2]
        images = self._preprocess(tile_bgr)
        # 与训练评估一致：orig_target_sizes 为原图宽高，框坐标落在该像素系
        sizes = np.asarray([[int(w), int(h)]], dtype=np.int64)
        labels, boxes, scores = self.session.run(
            self._out_names,
            {self._image_name: images, self._size_name: sizes},
        )
        labels_a = np.asarray(labels)
        boxes_a = np.asarray(boxes)
        scores_a = np.asarray(scores)
        if labels_a.ndim == 1:
            labels_a = labels_a[None, ...]
            boxes_a = boxes_a[None, ...]
            scores_a = scores_a[None, ...]
        out: list[dict[str, Any]] = []
        lab = labels_a[0]
        box = boxes_a[0]
        sco = scores_a[0]
        n = min(len(lab), len(box), len(sco))
        for i in range(n):
            score = float(sco[i])
            if score < conf:
                continue
            xyxy = np.asarray(box[i], dtype=float).reshape(-1)
            if xyxy.size < 4:
                continue
            gx1 = float(xyxy[0]) + ox
            gy1 = float(xyxy[1]) + oy
            gx2 = float(xyxy[2]) + ox
            gy2 = float(xyxy[3]) + oy
            cls_id = int(lab[i])
            out.append(
                {
                    "name": self.names.get(cls_id, str(cls_id)),
                    "score": score,
                    "xyxy": [gx1, gy1, gx2, gy2],
                    "obb": xyxy_to_obb(gx1, gy1, gx2, gy2),
                }
            )
        return out


def _ensure_rknpu_drm_env() -> None:
    """RK3588：NPU 走 DRM；优先 renderD129（fdab0000.npu）。"""
    import os

    if os.environ.get("RKNPU_DRM_DEVICE", "").strip():
        return
    for candidate in ("/dev/dri/renderD129", "/dev/dri/renderD128"):
        if Path(candidate).exists():
            os.environ["RKNPU_DRM_DEVICE"] = candidate
            logger.info("RKNPU_DRM_DEVICE=%s", candidate)
            return


def _rtdetr_postprocess_logits_boxes(
    pred_logits: np.ndarray,
    pred_boxes: np.ndarray,
    *,
    orig_w: int,
    orig_h: int,
    class_names: list[str],
    conf: float,
    num_top_queries: int = 300,
    ox: int = 0,
    oy: int = 0,
) -> list[dict[str, Any]]:
    """CPU：sigmoid → TopK → cxcywh 归一化 → xyxy 像素（相对原图 + tile 偏移）。"""
    logits = np.asarray(pred_logits)
    boxes = np.asarray(pred_boxes)
    if logits.ndim == 3:
        logits = logits[0]
    if boxes.ndim == 3:
        boxes = boxes[0]
    num_classes = max(1, len(class_names))
    scores = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    flat = scores.reshape(-1)
    k = min(int(num_top_queries), int(flat.size))
    if k <= 0:
        return []
    idx = np.argpartition(-flat, kth=k - 1)[:k]
    idx = idx[np.argsort(-flat[idx])]
    labels = (idx % num_classes).astype(np.int64)
    q_idx = (idx // num_classes).astype(np.int64)
    sel_scores = flat[idx]
    sel_boxes = boxes[q_idx]
    cx, cy, bw, bh = sel_boxes.T
    x1 = (cx - bw / 2.0) * orig_w
    y1 = (cy - bh / 2.0) * orig_h
    x2 = (cx + bw / 2.0) * orig_w
    y2 = (cy + bh / 2.0) * orig_h
    out: list[dict[str, Any]] = []
    for i in range(k):
        score = float(sel_scores[i])
        if score < conf:
            continue
        gx1 = float(x1[i]) + ox
        gy1 = float(y1[i]) + oy
        gx2 = float(x2[i]) + ox
        gy2 = float(y2[i]) + oy
        cls_id = int(labels[i])
        out.append(
            {
                "name": class_names[cls_id]
                if 0 <= cls_id < len(class_names)
                else str(cls_id),
                "score": score,
                "xyxy": [gx1, gy1, gx2, gy2],
                "obb": xyxy_to_obb(gx1, gy1, gx2, gy2),
            }
        )
    return out


class RtdetrRknnSession:
    """RT-DETRv2 RKNN 友好图：单输入 images → pred_logits / pred_boxes（后处理在 CPU）。

    仅 RK3588 等 NPU 环境需要；GPU/CPU 机继续用 ``RtdetrOnnxSession``。
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        class_names: list[str],
        imgsz: int = 640,
        device: str | None = None,
        num_top_queries: int = 300,
    ) -> None:
        import os

        _ensure_rknpu_drm_env()
        self.model_path = str(Path(model_path).resolve())
        self.names = {i: str(n) for i, n in enumerate(class_names)}
        self.class_names = [str(n) for n in class_names]
        self.imgsz = max(1, int(imgsz or 640))
        self.num_top_queries = max(1, int(num_top_queries))
        self.device = str(device or "rknn")
        self._backend = ""
        self._rknn = None

        # 板上优先 lite；无则 toolkit2 RKNN
        try:
            from rknnlite.api import RKNNLite

            rknn = RKNNLite(verbose=False)
            ret = rknn.load_rknn(self.model_path)
            if ret != 0:
                raise RuntimeError(f"RKNNLite.load_rknn 失败 ret={ret}")
            ret = rknn.init_runtime()
            if ret != 0:
                rknn.release()
                raise RuntimeError(
                    f"RKNNLite.init_runtime 失败 ret={ret}；"
                    "确认 RKNPU_DRM_DEVICE 指向 NPU（常见 /dev/dri/renderD129），"
                    "且进程有 video/render 权限（或 root）"
                )
            self._rknn = rknn
            self._backend = "rknnlite"
        except Exception as lite_exc:
            logger.warning("RKNNLite 不可用，尝试 rknn.api: %s", lite_exc)
            try:
                from rknn.api import RKNN
            except ImportError as exc:
                raise ImportError(
                    "加载 .rknn 需要 rknnlite 或 rknn-toolkit2（RK3588 环境）"
                ) from exc
            rknn = RKNN(verbose=False)
            ret = rknn.load_rknn(self.model_path)
            if ret != 0:
                raise RuntimeError(f"RKNN.load_rknn 失败 ret={ret}")
            try:
                ret = rknn.init_runtime(target="rk3588")
            except Exception:
                ret = -1
            if ret != 0:
                ret = rknn.init_runtime()
            if ret != 0:
                rknn.release()
                raise RuntimeError(f"RKNN.init_runtime 失败 ret={ret}") from lite_exc
            self._rknn = rknn
            self._backend = "rknn"

        # 避免未使用环境变量告警（device 仅作日志）
        _ = os.environ.get("RKNPU_DRM_DEVICE", "")
        logger.info(
            "加载 RT-DETRv2 RKNN: path=%s backend=%s imgsz=%s names=%s drm=%s",
            self.model_path,
            self._backend,
            self.imgsz,
            self.names,
            os.environ.get("RKNPU_DRM_DEVICE", ""),
        )

    def _preprocess_nhwc_uint8(self, image_bgr: np.ndarray) -> np.ndarray:
        work = image_bgr
        if work.ndim == 2:
            work = cv2.cvtColor(work, cv2.COLOR_GRAY2BGR)
        elif work.ndim == 3 and work.shape[2] == 1:
            work = cv2.cvtColor(work[:, :, 0], cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)
        side = max(1, int(self.imgsz))
        if rgb.shape[0] != side or rgb.shape[1] != side:
            rgb = cv2.resize(rgb, (side, side), interpolation=cv2.INTER_LINEAR)
        return np.expand_dims(np.ascontiguousarray(rgb), 0)

    def predict_tile(
        self, tile_bgr: np.ndarray, *, conf: float, ox: int, oy: int
    ) -> list[dict[str, Any]]:
        if self._rknn is None:
            raise RuntimeError("RKNN 会话未初始化")
        h, w = tile_bgr.shape[:2]
        blob = self._preprocess_nhwc_uint8(tile_bgr)
        outputs = self._rknn.inference(inputs=[blob])
        if not outputs or len(outputs) < 2:
            raise RuntimeError(
                f"RKNN 推理输出异常: type={type(outputs)} "
                f"len={len(outputs) if outputs else 0}"
            )
        return _rtdetr_postprocess_logits_boxes(
            outputs[0],
            outputs[1],
            orig_w=w,
            orig_h=h,
            class_names=self.class_names,
            conf=float(conf),
            num_top_queries=self.num_top_queries,
            ox=ox,
            oy=oy,
        )

    def release(self) -> None:
        if self._rknn is not None:
            try:
                self._rknn.release()
            except Exception:
                pass
            self._rknn = None


def _looks_like_coco_names(names: list[str]) -> bool:
    return len(names) >= 80 and "person" in names[:5]


class RfdetrPthSession:
    """检测 mark 训练检查点（.pth）：轴对齐框，类名优先读检查点。"""

    def __init__(
        self,
        model_path: str | Path,
        *,
        class_names: list[str],
        imgsz: int = 0,
        device: str | None = None,
    ) -> None:
        try:
            from rfdetr import RFDETR
        except ImportError as exc:
            raise ImportError(
                "检测 mark .pth 需要 rfdetr>=1.11.2，请安装 "
                "scanly/defects/predict/requirements.txt"
            ) from exc
        self.model_path = str(Path(model_path).resolve())
        kwargs: dict[str, Any] = {}
        side = int(imgsz or 0)
        if side > 0:
            kwargs["resolution"] = side
        if device:
            kwargs["device"] = str(device)
        logger.info("加载检测 mark 权重: %s", self.model_path)
        try:
            self.model = RFDETR.from_checkpoint(
                self.model_path, trust_checkpoint=True, **kwargs
            )
        except TypeError:
            from rfdetr import RFDETRNano

            self.model = RFDETRNano(pretrain_weights=self.model_path, **kwargs)
        loaded = [str(n) for n in (getattr(self.model, "class_names", None) or [])]
        fallback = [str(n) for n in class_names if str(n).strip() and str(n) != "defect"]
        if loaded and not _looks_like_coco_names(loaded):
            names = loaded
        elif fallback:
            names = fallback
        else:
            names = loaded or ["defect"]
        self.names = {i: n for i, n in enumerate(names)}
        logger.info(
            "检测 mark 已加载: path=%s names=%s resolution=%s",
            self.model_path,
            names,
            getattr(getattr(self.model, "model_config", None), "resolution", side),
        )

    def predict_tile(
        self, tile_bgr: np.ndarray, *, conf: float, ox: int, oy: int
    ) -> list[dict[str, Any]]:
        from PIL import Image

        work = tile_bgr
        if work.ndim == 2:
            work = cv2.cvtColor(work, cv2.COLOR_GRAY2BGR)
        elif work.ndim == 3 and work.shape[2] == 1:
            work = cv2.cvtColor(work[:, :, 0], cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        try:
            raw = self.model.predict(
                image, threshold=float(conf), include_source_image=False
            )
        except TypeError:
            raw = self.model.predict(image, threshold=float(conf))
        if isinstance(raw, (list, tuple)):
            raw = raw[0] if raw else None
        xyxy = None if raw is None else getattr(raw, "xyxy", None)
        if xyxy is None or len(xyxy) == 0:
            return []
        confs = getattr(raw, "confidence", None)
        cls_ids = getattr(raw, "class_id", None)
        name_arr = None
        data = getattr(raw, "data", None)
        if isinstance(data, dict):
            name_arr = data.get("class_name")
        out: list[dict[str, Any]] = []
        for i, box in enumerate(xyxy):
            score = float(confs[i]) if confs is not None else 1.0
            if score < conf:
                continue
            name = ""
            if name_arr is not None and i < len(name_arr):
                name = str(name_arr[i] or "")
            cls_id = int(cls_ids[i]) if cls_ids is not None else 0
            if not name or name == "__background__":
                name = self.names.get(cls_id, "")
            if not name or name == "__background__":
                continue
            coords = np.asarray(box, dtype=float).reshape(-1)
            if coords.size < 4:
                continue
            gx1 = float(coords[0]) + ox
            gy1 = float(coords[1]) + oy
            gx2 = float(coords[2]) + ox
            gy2 = float(coords[3]) + oy
            out.append(
                {
                    "name": name,
                    "score": score,
                    "xyxy": [gx1, gy1, gx2, gy2],
                    "obb": xyxy_to_obb(gx1, gy1, gx2, gy2),
                }
            )
        return out


class DefectPredictAll:
    """加载一次检测/OBB 模型，重复推理。"""

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        scheme_path: str | Path | None = None,
        predict_cfg: dict[str, Any] | None = None,
        device: str | None = None,
    ) -> None:
        cfg = dict(predict_cfg or {})
        if not cfg and DEFAULT_PREDICT_JSON.is_file():
            cfg = load_json(DEFAULT_PREDICT_JSON)
        self.predict_cfg = cfg
        self.clip_size = int(cfg.get("clip_size") or 0)
        self.overlap_size = int(cfg.get("overlap_size") or 120)
        self.conf = float(cfg.get("conf") or 0.25)
        self.iou = float(cfg.get("iou") or 0.45)
        post = cfg.get("post_process") or {}
        ior_raw = post.get("ior_same")
        self.ior_same = float(ior_raw) if ior_raw is not None else None
        self.suppress_by_class = (
            dict(post["suppress_by_class"])
            if isinstance(post.get("suppress_by_class"), dict)
            else {}
        )
        self.cross_class_suppress = (
            dict(post["cross_class_suppress"])
            if isinstance(post.get("cross_class_suppress"), dict)
            else {}
        )
        self.default_mm_per_px = float(cfg.get("mm_per_px") or 0.03)
        self.imgsz = int(cfg.get("imgsz") or 0)
        self.class_names = _parse_class_names(cfg.get("class_names"))
        self.device = device if device is not None else cfg.get("device")
        scheme_file = Path(scheme_path) if scheme_path else DEFAULT_SCHEME_JSON
        self.scheme_path = scheme_file
        self.base_scheme = load_json(scheme_file)
        self._scheme_lock = threading.Lock()
        detect_path = resolve_model_path(model_path or cfg.get("model_path") or "")
        obb_path = resolve_model_path(cfg.get("obb_model_path") or "")
        self.default_infer_type = normalize_infer_type(
            cfg.get("infer_type"), default="obb"
        )
        # RT-DETRv2 ONNX 与检测 mark .pth 仅 detect：不要把唯一路径误当成 OBB
        if (
            self.default_infer_type == "obb"
            and not obb_path
            and detect_path
            and str(detect_path).lower().endswith(".pth")
        ):
            logger.warning(
                "检测 mark .pth 仅支持 detect，已将默认 infer_type 从 obb 改为 detect: %s",
                detect_path,
            )
            self.default_infer_type = "detect"
        if (
            self.default_infer_type == "obb"
            and not obb_path
            and detect_path
            and str(detect_path).lower().endswith(".onnx")
        ):
            try:
                if probe_onnx_kind(detect_path) == "rtdetr":
                    logger.warning(
                        "RT-DETRv2 ONNX 仅支持 detect，已将默认 infer_type 从 obb 改为 detect: %s",
                        detect_path,
                    )
                    self.default_infer_type = "detect"
            except Exception as exc:
                logger.warning("探测 ONNX 类型失败，仍按配置处理: %s", exc)
        if (
            self.default_infer_type == "obb"
            and not obb_path
            and detect_path
            and str(detect_path).lower().endswith(".rknn")
        ):
            logger.warning(
                "RT-DETRv2 RKNN 仅支持 detect，已将默认 infer_type 从 obb 改为 detect: %s",
                detect_path,
            )
            self.default_infer_type = "detect"
        if self.default_infer_type == "obb" and not obb_path and detect_path:
            obb_path = detect_path
            detect_path = ""
        self.model_path = detect_path
        self.obb_model_path = obb_path
        self._models: dict[str, Any] = {}
        self._names: dict[str, dict[int, str]] = {"detect": {}, "obb": {}}
        self._infer_lock = threading.Lock()
        if detect_path:
            self._load_model(detect_path, "detect")
        if obb_path:
            self._load_model(obb_path, "obb")
        # predict 级 NG 总开关；缺省 true。false 时强制 channels.ng=false
        self.ng_enable = True if cfg.get("ng_enable") is None else bool(cfg.get("ng_enable"))
        self.cls_enable = bool(cfg.get("cls_enable"))
        self.cls_backend = str(cfg.get("cls_backend") or "vlm").strip().lower()
        self.cls_model_path = resolve_model_path(cfg.get("cls_model_path") or "")
        self.cls_vlm_base = str(cfg.get("cls_vlm_base") or "").strip()
        self.cls_imgsz = int(cfg.get("cls_imgsz") or 224)
        self.cls_conf = float(cfg.get("cls_conf") or 0.0)
        self.cls_pad_ratio = float(cfg.get("cls_pad_ratio") or 0.05)
        self.cls_batch_size = max(1, int(cfg.get("cls_batch_size") or 4))
        drop_raw = cfg.get("cls_drop_names")
        if drop_raw is None:
            self.cls_drop_names = {"other"}
        elif isinstance(drop_raw, str):
            self.cls_drop_names = {drop_raw.strip()} if drop_raw.strip() else set()
        else:
            self.cls_drop_names = {str(x).strip() for x in drop_raw if str(x).strip()}
        cls_names_raw = cfg.get("cls_class_names")
        if isinstance(cls_names_raw, (list, tuple)):
            self.cls_class_names = [str(x).strip() for x in cls_names_raw if str(x).strip()]
        else:
            self.cls_class_names = []
        self._cls_model: Any = None
        if self.cls_enable:
            self._load_cls_model()

    def _load_model(self, model_path: str, infer_type: str) -> None:
        p = Path(model_path)
        if not p.is_file():
            logger.warning("%s 模型文件不存在，服务可启动但该类型预测未就绪: %s", infer_type, p)
            return
        suffix = p.suffix.lower()
        if suffix == ".pth":
            if infer_type == "obb":
                logger.warning(
                    "检测 mark .pth 不能作为 OBB 权重，改注册为 detect: %s", p
                )
                infer_type = "detect"
                if not self.model_path:
                    self.model_path = str(p)
                if self.obb_model_path == str(p):
                    self.obb_model_path = ""
                if self.default_infer_type == "obb":
                    self.default_infer_type = "detect"
            try:
                session = RfdetrPthSession(
                    p,
                    class_names=self.class_names,
                    imgsz=self.imgsz,
                    device=None if self.device is None else str(self.device),
                )
            except Exception as exc:
                logger.warning("加载检测 mark .pth 失败: %s", exc)
                return
            self._models[infer_type] = session
            self._names[infer_type] = dict(session.names)
            if session.names:
                self.class_names = [session.names[i] for i in sorted(session.names)]
            return
        if suffix == ".rknn":
            if infer_type == "obb":
                logger.warning(
                    "RT-DETRv2 RKNN 不能作为 OBB 权重，改注册为 detect: %s", p
                )
                infer_type = "detect"
                if not self.model_path:
                    self.model_path = str(p)
                if self.obb_model_path == str(p):
                    self.obb_model_path = ""
                if self.default_infer_type == "obb":
                    self.default_infer_type = "detect"
            try:
                session = RtdetrRknnSession(
                    p,
                    class_names=self.class_names,
                    imgsz=self.imgsz if int(self.imgsz or 0) > 0 else 640,
                    device=None if self.device is None else str(self.device),
                )
            except Exception as exc:
                logger.warning("加载 RT-DETRv2 RKNN 失败: %s", exc)
                return
            self._models[infer_type] = session
            self._names[infer_type] = dict(session.names)
            if session.names:
                self.class_names = [session.names[i] for i in sorted(session.names)]
            return
        if suffix == ".onnx":
            try:
                kind = probe_onnx_kind(p)
            except Exception as exc:
                logger.warning("无法探测 ONNX 类型，跳过加载 %s: %s", p, exc)
                return
            if kind == "rtdetr":
                if infer_type == "obb":
                    logger.warning(
                        "RT-DETRv2 ONNX 不能作为 OBB 权重，改注册为 detect: %s", p
                    )
                    infer_type = "detect"
                    if not self.model_path:
                        self.model_path = str(p)
                    if self.obb_model_path == str(p):
                        self.obb_model_path = ""
                    if self.default_infer_type == "obb":
                        self.default_infer_type = "detect"
                try:
                    session = RtdetrOnnxSession(
                        p,
                        class_names=self.class_names,
                        imgsz=self.imgsz,
                        device=str(self.device or "cpu"),
                    )
                except Exception as exc:
                    logger.warning("加载 RT-DETRv2 ONNX 失败: %s", exc)
                    return
                self._models[infer_type] = session
                self._names[infer_type] = dict(session.names)
                return
            # YOLO 导出 ONNX：走 Ultralytics
        try:
            from ultralytics import YOLO
        except Exception as exc:
            logger.warning("未安装 ultralytics，无法加载模型: %s", exc)
            return
        task = "obb" if infer_type == "obb" else "detect"
        logger.info("加载%s模型: %s", infer_type, p)
        try:
            model = YOLO(str(p), task=task)
        except Exception as exc:
            logger.warning("加载模型失败 %s: %s", p, exc)
            return
        names = getattr(model, "names", {}) or {}
        if isinstance(names, dict):
            name_map = {int(k): str(v) for k, v in names.items()}
        else:
            name_map = {i: str(n) for i, n in enumerate(names)}
        self._models[infer_type] = model
        self._names[infer_type] = name_map

    def _load_cls_model(self) -> None:
        if not self.cls_model_path:
            logger.warning("cls_enable=true 但未配置 cls_model_path，分类降级关闭")
            return
        if self.cls_backend not in {"vlm", "qwen-vlm", "qwen_vlm", "qwen3_vl"}:
            logger.warning("不支持的 cls_backend=%s，分类降级关闭", self.cls_backend)
            return
        try:
            from model_cls_qwen_vlm import ModelClsQwenVlm
        except Exception as exc:
            logger.warning("无法导入 VLM 分类模块: %s", exc)
            return
        try:
            self._cls_model = ModelClsQwenVlm(
                self.cls_model_path,
                device=None if self.device is None else str(self.device),
                vlm_base=self.cls_vlm_base or None,
                image_size=self.cls_imgsz,
                class_map=self.cls_class_names or None,
                batch_size=self.cls_batch_size,
            )
        except Exception as exc:
            logger.warning(
                "加载分类模型失败，降级为仅检测: path=%s err=%s",
                self.cls_model_path,
                exc,
            )
            self._cls_model = None

    def is_ready(self, infer_type: str | None = None) -> bool:
        kind = infer_type or self.default_infer_type
        return self._models.get(kind) is not None

    def readiness_payload(self) -> dict[str, Any]:
        default_type = self.default_infer_type
        detect_loaded = self._models.get("detect") is not None
        obb_loaded = self._models.get("obb") is not None
        cls_loaded = self._cls_model is not None
        ready = self.is_ready(default_type)
        if ready:
            msg = "ok"
            if self.cls_enable and not cls_loaded:
                msg = "ok（分类未加载，仅检测）"
        elif default_type == "obb":
            msg = "OBB模型未加载" if not self.obb_model_path else f"模型文件不存在: {self.obb_model_path}"
            if not self.obb_model_path and not self.model_path:
                msg = "未配置 model_path / obb_model_path"
        else:
            msg = "检测模型未加载" if not self.model_path else f"模型文件不存在: {self.model_path}"
            if not self.model_path and not self.obb_model_path:
                msg = "未配置 model_path"
        return {
            "ready": ready,
            "model_loaded": ready,
            "infer_type": default_type,
            "detect_loaded": detect_loaded,
            "obb_loaded": obb_loaded,
            "cls_enable": bool(self.cls_enable),
            "cls_loaded": cls_loaded,
            "cls_backend": self.cls_backend if self.cls_enable else "",
            "cls_model_path": self.cls_model_path,
            "model_path": self.model_path,
            "obb_model_path": self.obb_model_path,
            "scheme_name": str(self.base_scheme.get("scheme_name") or ""),
            "msg": msg,
        }

    def _classify_detections(
        self, image_bgr: np.ndarray, dets: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        if self._cls_model is None or not dets:
            return dets
        crops: list[np.ndarray] = []
        valid_idx: list[int] = []
        for i, det in enumerate(dets):
            crop = crop_xyxy_bgr(
                image_bgr, det["xyxy"], pad_ratio=self.cls_pad_ratio
            )
            if crop is None:
                continue
            crops.append(crop)
            valid_idx.append(i)
        if not crops:
            return []
        with self._infer_lock:
            preds = self._cls_model.predict_batch(
                crops, max_batch=self.cls_batch_size
            )
        out: list[dict[str, Any]] = []
        pred_by_i = {valid_idx[j]: preds[j] for j in range(len(valid_idx))}
        for i, det in enumerate(dets):
            pred = pred_by_i.get(i)
            if pred is None:
                continue
            name = str(pred.get("class_name") or "")
            score = float(pred.get("conf") or 0.0)
            if not name:
                continue
            if name in self.cls_drop_names:
                continue
            if score < self.cls_conf:
                continue
            item = dict(det)
            item["det_name"] = str(det.get("name") or "")
            item["det_score"] = float(det.get("score") or 0.0)
            item["name"] = name
            item["score"] = score
            out.append(item)
        return out

    def _detect_bgr(
        self, image_bgr: np.ndarray, *, infer_type: str
    ) -> list[dict[str, Any]]:
        model = self._models.get(infer_type)
        if model is None:
            raise RuntimeError(
                "OBB模型未加载" if infer_type == "obb" else "检测模型未加载"
            )
        names = self._names.get(infer_type) or {}
        h, w = image_bgr.shape[:2]
        raw: list[dict[str, Any]] = []
        with self._infer_lock:
            for x1, y1, x2, y2 in iter_tiles(h, w, self.clip_size, self.overlap_size):
                tile = np.ascontiguousarray(image_bgr[y1:y2, x1:x2])
                if isinstance(
                    model, (RtdetrOnnxSession, RtdetrRknnSession, RfdetrPthSession)
                ):
                    raw.extend(
                        model.predict_tile(
                            tile, conf=self.conf, ox=x1, oy=y1
                        )
                    )
                    continue
                kwargs: dict[str, Any] = {
                    "conf": self.conf,
                    "iou": self.iou,
                    "verbose": False,
                }
                if self.device:
                    kwargs["device"] = self.device
                preds = model.predict(tile, **kwargs)
                if not preds:
                    continue
                if infer_type == "obb":
                    raw.extend(_parse_obb_pred(preds[0], names, x1, y1))
                else:
                    raw.extend(_parse_detect_pred(preds[0], names, x1, y1))
        post_cfg: dict[str, Any] = {}
        if self.ior_same is not None:
            post_cfg["ior_same"] = self.ior_same
        if self.suppress_by_class:
            post_cfg["suppress_by_class"] = self.suppress_by_class
        if self.cross_class_suppress:
            post_cfg["cross_class_suppress"] = self.cross_class_suppress
        return apply_post_process_boxes(raw, post_cfg, iou_thresh=self.iou)

    def predict_bgr(
        self,
        image_bgr: np.ndarray,
        *,
        image_path: str = "",
        board_id: str = "",
        camera_id: str = "",
        laminating: bool = False,
        mm_per_px: float | None = None,
        scheme_overlay: dict[str, Any] | None = None,
        infer_type: str | None = None,
    ) -> dict[str, Any]:
        kind = normalize_infer_type(infer_type, default=self.default_infer_type)
        scheme = merge_scheme(self.snapshot_scheme(), scheme_overlay)
        if not self.ng_enable:
            channels = dict(scheme.get("channels") or {})
            channels["ng"] = False
            scheme = {**scheme, "channels": channels}
        scale = float(
            mm_per_px
            if mm_per_px is not None
            else scheme.get("mm_per_px")
            if scheme.get("mm_per_px") is not None
            else self.default_mm_per_px
        )
        dets = self._detect_bgr(image_bgr, infer_type=kind)
        if self._cls_model is not None:
            dets = self._classify_detections(image_bgr, dets)
        reported = reported_names_from_dets(dets, scheme)
        results: list[dict[str, Any]] = []
        for det in dets:
            x1, y1, x2, y2 = det["xyxy"]
            obb = det.get("obb")
            if not isinstance(obb, dict):
                obb = xyxy_to_obb(x1, y1, x2, y2)
            extra: dict[str, Any] = {"infer_type": kind, "obb": obb}
            if "det_name" in det:
                extra["det_name"] = str(det.get("det_name") or "")
                extra["det_score"] = round(float(det.get("det_score") or 0.0), 4)
            name = str(det["name"])
            judged = judge_box(
                name=name,
                score=float(det["score"]),
                left=x1,
                top=y1,
                right=x2,
                bottom=y2,
                scheme=scheme,
                mm_per_px=scale,
                laminating=bool(laminating),
                width_px=float(obb.get("width") or 0),
                height_px=float(obb.get("height") or 0),
                extra=extra,
                confidence_override=effective_confidence(name, scheme, reported),
            )
            if judged is not None:
                results.append(judged)
        counts: dict[str, int] = dict(Counter(str(r["name"]) for r in results))
        ng_count = sum(1 for r in results if r.get("ng"))
        image_ok = ng_count == 0
        h, w = image_bgr.shape[:2]
        return {
            "code": 0,
            "msg": "ok",
            "engine": "scanly-defects-v1",
            "infer_type": kind,
            "board_id": board_id,
            "camera_id": camera_id,
            "scheme_name": str(scheme.get("scheme_name") or ""),
            "laminating": bool(laminating),
            "image_ok": image_ok,
            "board_ok": image_ok,
            "image": {"path": str(image_path or ""), "width": int(w), "height": int(h)},
            "counts": counts,
            "ng_count": ng_count,
            "label_count": sum(1 for r in results if r.get("need_label")),
            "discharge_count": sum(1 for r in results if r.get("need_discharge")),
            "results": results,
        }

    def predict_cameras(
        self,
        cameras: list[dict[str, Any]],
        *,
        board_id: str = "",
        laminating: bool = False,
        mm_per_px: float | None = None,
        scheme_overlay: dict[str, Any] | None = None,
        infer_type: str | None = None,
    ) -> dict[str, Any]:
        kind = normalize_infer_type(infer_type, default=self.default_infer_type)
        grouped: list[dict[str, Any]] = []
        ng_any = False
        for item in cameras:
            if not isinstance(item, dict):
                raise ValueError("请求body必须包含相机与图片路径")
            cam = str(item.get("camera") or "").strip()
            if not cam:
                raise ValueError("camera不能为空")
            images = item.get("images")
            if not isinstance(images, list):
                raise ValueError("images必须是数组")
            slots: list[list[dict[str, Any]]] = []
            for raw_path in images:
                path = str(raw_path or "").strip()
                if not path:
                    raise ValueError("图片路径不能为空")
                one = self.predict_path(
                    path,
                    board_id=board_id,
                    camera_id=cam,
                    laminating=laminating,
                    mm_per_px=mm_per_px,
                    scheme_overlay=scheme_overlay,
                    infer_type=kind,
                )
                slots.append(list(one.get("results") or []))
                if not one.get("image_ok", True):
                    ng_any = True
            grouped.append({"camera": cam, "defects": slots})
        return {
            "code": 0,
            "msg": "ok",
            "engine": "scanly-defects-v1",
            "infer_type": kind,
            "board_id": board_id,
            "board_ok": not ng_any,
            "laminating": bool(laminating),
            "results": grouped,
        }

    def snapshot_scheme(self) -> dict[str, Any]:
        with self._scheme_lock:
            return deepcopy(self.base_scheme)

    def predict_path(self, image_path: str | Path, **kwargs: Any) -> dict[str, Any]:
        img = load_image_bgr(image_path)
        return self.predict_bgr(img, image_path=str(image_path), **kwargs)

    def scheme_view(self) -> dict[str, Any]:
        view = scheme_public_view(self.snapshot_scheme())
        view["code"] = 0
        view["msg"] = "ok"
        return view

    def apply_scheme_update(
        self,
        overlay: dict[str, Any],
        *,
        persist: bool = True,
        replace: bool = False,
    ) -> dict[str, Any]:
        with self._scheme_lock:
            if replace:
                stored = scheme_storage_dict(
                    {
                        "scheme_name": overlay.get("scheme_name")
                        or self.base_scheme.get("scheme_name")
                        or "",
                        "mm_per_px": overlay.get("mm_per_px")
                        if overlay.get("mm_per_px") is not None
                        else self.base_scheme.get("mm_per_px"),
                        "channels": overlay.get("channels")
                        or self.base_scheme.get("channels"),
                        "defects": overlay.get("defects") or [],
                    }
                )
            else:
                stored = scheme_storage_dict(merge_scheme(self.base_scheme, overlay))
            if persist:
                try:
                    save_json(self.scheme_path, stored)
                except OSError as exc:
                    raise RuntimeError("写入方案文件失败") from exc
            self.base_scheme = stored
        view = scheme_public_view(stored)
        view["code"] = 0
        view["msg"] = "ok"
        view["persisted"] = bool(persist)
        return view
