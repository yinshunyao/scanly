package infer

import "sort"

// NMS 同类去重（合并，与 Python nms_boxes 一致）：
// IoU>=iouThresh 或（可选）IoS>=iorSame 时并入幸存框；
// 置信度取 max；几何取两框交集并重建 OBB。
func NMS(dets []Det, iouThresh float64) []Det {
	return NMSWithIoR(dets, iouThresh, nil)
}

func NMSWithIoR(dets []Det, iouThresh float64, iorSame *float64) []Det {
	if len(dets) == 0 {
		return dets
	}
	work := make([]Det, len(dets))
	copy(work, dets)
	order := make([]int, len(work))
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(i, j int) bool {
		return work[order[i]].Score > work[order[j]].Score
	})
	keepIdx := make([]int, 0, len(work))
	for len(order) > 0 {
		i := order[0]
		order = order[1:]
		keepIdx = append(keepIdx, i)
		remain := order[:0]
		ai := work[i].XYXY
		for _, j := range order {
			same := work[i].Name == work[j].Name
			if !same {
				remain = append(remain, j)
				continue
			}
			bj := work[j].XYXY
			iouHit := iouXYXY(ai, bj) >= iouThresh
			iosHit := iorSame != nil && iosXYXY(ai, bj) >= *iorSame
			if iouHit || iosHit {
				mergeNMSSurvivor(&work[i], work[j])
				ai = work[i].XYXY
				continue
			}
			remain = append(remain, j)
		}
		order = remain
	}
	out := make([]Det, 0, len(keepIdx))
	for _, i := range keepIdx {
		out = append(out, work[i])
	}
	return out
}

func mergeNMSSurvivor(survivor *Det, other Det) {
	if other.Score > survivor.Score {
		survivor.Score = other.Score
	}
	inter, ok := xyxyIntersection(survivor.XYXY, other.XYXY)
	if !ok {
		return
	}
	survivor.XYXY = inter
	survivor.OBB = xyxyToOBB(inter[0], inter[1], inter[2], inter[3])
}

func xyxyIntersection(a, b [4]float64) ([4]float64, bool) {
	x1 := max(a[0], b[0])
	y1 := max(a[1], b[1])
	x2 := min(a[2], b[2])
	y2 := min(a[3], b[3])
	if x2 <= x1 || y2 <= y1 {
		return [4]float64{}, false
	}
	return [4]float64{x1, y1, x2, y2}, true
}

func iouXYXY(a, b [4]float64) float64 {
	ix1 := max(a[0], b[0])
	iy1 := max(a[1], b[1])
	ix2 := min(a[2], b[2])
	iy2 := min(a[3], b[3])
	iw := max(0.0, ix2-ix1)
	ih := max(0.0, iy2-iy1)
	inter := iw * ih
	if inter <= 0 {
		return 0
	}
	areaA := max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1])
	areaB := max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1])
	union := areaA + areaB - inter
	if union <= 0 {
		return 0
	}
	return inter / union
}

// iosXYXY Intersection over Smaller-area：小框被大框套住的比例。
func iosXYXY(a, b [4]float64) float64 {
	ix1 := max(a[0], b[0])
	iy1 := max(a[1], b[1])
	ix2 := min(a[2], b[2])
	iy2 := min(a[3], b[3])
	iw := max(0.0, ix2-ix1)
	ih := max(0.0, iy2-iy1)
	inter := iw * ih
	if inter <= 0 {
		return 0
	}
	areaA := max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1])
	areaB := max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1])
	smaller := min(areaA, areaB)
	if smaller <= 0 {
		return 0
	}
	return inter / smaller
}

func boxesOverlap(a, b [4]float64, iouThresh, iosThresh float64) bool {
	if iouThresh > 0 && iouXYXY(a, b) >= iouThresh {
		return true
	}
	if iosThresh > 0 && iosXYXY(a, b) >= iosThresh {
		return true
	}
	return false
}
