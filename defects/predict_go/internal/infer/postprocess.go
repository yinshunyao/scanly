package infer

import (
	"sort"

	"scanly/defects/predict_go/internal/config"
)

// ApplyPostProcess 与 Python apply_post_process_boxes 对齐：
// 同类合并 NMS → suppress_by_class → cross_class_suppress。
func ApplyPostProcess(dets []Det, iouThresh float64, post config.PostProcess) []Det {
	out := dets
	var ior *float64
	if post.IorSame != nil {
		v := *post.IorSame
		ior = &v
	}
	out = NMSWithIoR(out, iouThresh, ior)
	out = SuppressByClass(out, post.SuppressByClass)
	out = CrossClassSuppress(out, post.CrossClassSuppress)
	return out
}

// SuppressByClass 定向抑制：by 类（score≥by_conf）与 suppress 重叠则删 suppress。
func SuppressByClass(dets []Det, cfg *config.SuppressByClass) []Det {
	if cfg == nil || !cfg.Enable || len(dets) == 0 || len(cfg.Rules) == 0 {
		return dets
	}
	drop := make(map[int]struct{})
	for _, rule := range cfg.Rules {
		byName := rule.By
		suppressName := rule.Suppress
		if byName == "" || suppressName == "" {
			continue
		}
		iouR := 0.3
		if rule.IoU != nil {
			iouR = *rule.IoU
		}
		iosR := 0.65
		if rule.IoS != nil {
			iosR = *rule.IoS
		}
		byConf := 0.0
		if rule.ByConf != nil {
			byConf = *rule.ByConf
		}
		var anchors []Det
		for _, d := range dets {
			if d.Name == byName && d.Score >= byConf {
				anchors = append(anchors, d)
			}
		}
		if len(anchors) == 0 {
			continue
		}
		for j, box := range dets {
			if _, ok := drop[j]; ok {
				continue
			}
			if box.Name != suppressName {
				continue
			}
			for _, anc := range anchors {
				if boxesOverlap(anc.XYXY, box.XYXY, iouR, iosR) {
					drop[j] = struct{}{}
					break
				}
			}
		}
	}
	if len(drop) == 0 {
		return dets
	}
	out := make([]Det, 0, len(dets)-len(drop))
	for i, d := range dets {
		if _, ok := drop[i]; ok {
			continue
		}
		out = append(out, d)
	}
	return out
}

// CrossClassSuppress 易混类对 WTA：pairs 内异类重叠时留更高分。
func CrossClassSuppress(dets []Det, cfg *config.CrossClassSuppress) []Det {
	if cfg == nil || !cfg.Enable || len(dets) == 0 || len(cfg.Pairs) == 0 {
		return dets
	}
	iouC := 0.3
	if cfg.IoU != nil {
		iouC = *cfg.IoU
	}
	iosC := 0.65
	if cfg.IoS != nil {
		iosC = *cfg.IoS
	}
	scoreGap := 0.0
	if cfg.ScoreGap != nil {
		scoreGap = *cfg.ScoreGap
	}
	pairSet := make(map[[2]string]struct{})
	for _, pair := range cfg.Pairs {
		if len(pair) < 2 {
			continue
		}
		a, b := pair[0], pair[1]
		if a == "" || b == "" || a == b {
			continue
		}
		pairSet[pairKey(a, b)] = struct{}{}
	}
	if len(pairSet) == 0 {
		return dets
	}
	order := make([]int, len(dets))
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(i, j int) bool {
		return dets[order[i]].Score > dets[order[j]].Score
	})
	keep := make([]int, 0, len(dets))
	suppressed := make(map[int]struct{})
	keptSet := make(map[int]struct{})
	for _, i := range order {
		if _, ok := suppressed[i]; ok {
			continue
		}
		keep = append(keep, i)
		keptSet[i] = struct{}{}
		ai := dets[i].XYXY
		ni := dets[i].Name
		si := dets[i].Score
		for _, j := range order {
			if j == i {
				continue
			}
			if _, ok := suppressed[j]; ok {
				continue
			}
			if _, ok := keptSet[j]; ok {
				continue
			}
			nj := dets[j].Name
			if _, ok := pairSet[pairKey(ni, nj)]; !ok {
				continue
			}
			if !boxesOverlap(ai, dets[j].XYXY, iouC, iosC) {
				continue
			}
			sj := dets[j].Score
			if scoreGap > 0 && (si-sj) < scoreGap {
				continue
			}
			suppressed[j] = struct{}{}
		}
	}
	out := make([]Det, 0, len(keep))
	for _, i := range keep {
		out = append(out, dets[i])
	}
	return out
}

func pairKey(a, b string) [2]string {
	if a < b {
		return [2]string{a, b}
	}
	return [2]string{b, a}
}
