package infer

import (
	"fmt"
	"image"
	"math"
	"strings"

	"github.com/disintegration/imaging"
	ort "github.com/yalue/onnxruntime_go"
)

const (
	kindYOLO   = "yolo"
	kindRTDETR = "rtdetr"
)

func normalizeKind(raw string) string {
	k := strings.ToLower(strings.TrimSpace(raw))
	switch k {
	case "rtdetr", "rt-detr", "rtdetrv2", "detr":
		return kindRTDETR
	case "yolo", "ultralytics", "obb", "detect":
		// detect/obb 是任务，不是引擎；空/未知走探测
		if k == "yolo" || k == "ultralytics" {
			return kindYOLO
		}
		return ""
	default:
		return ""
	}
}

func probeONNXKind(inputs, outputs []ort.InputOutputInfo) string {
	in := map[string]struct{}{}
	for _, x := range inputs {
		in[strings.TrimSpace(x.Name)] = struct{}{}
	}
	if _, ok := in["images"]; ok {
		if _, ok2 := in["orig_target_sizes"]; ok2 {
			return kindRTDETR
		}
	}
	_ = outputs
	return kindYOLO
}

func pickIONames(infos []ort.InputOutputInfo, prefer []string) []string {
	byName := map[string]string{}
	order := make([]string, 0, len(infos))
	for _, x := range infos {
		name := strings.TrimSpace(x.Name)
		byName[name] = name
		order = append(order, name)
	}
	out := make([]string, 0, len(prefer))
	for _, p := range prefer {
		if _, ok := byName[p]; ok {
			out = append(out, p)
		}
	}
	if len(out) == len(prefer) {
		return out
	}
	// 回退：按 ONNX 声明顺序取前 N 个
	n := len(prefer)
	if n > len(order) {
		n = len(order)
	}
	return append([]string{}, order[:n]...)
}

// resizeCHW 与 Python RtdetrOnnxSession._preprocess 一致：直接缩放到 size×size（无 letterbox）。
func resizeCHW(src image.Image, size int) ([]float32, int, int) {
	nrgba := ToNRGBA(src)
	b := nrgba.Bounds()
	w, h := b.Dx(), b.Dy()
	if w < 1 {
		w = 1
	}
	if h < 1 {
		h = 1
	}
	if size < 1 {
		size = 1024
	}
	resized := imaging.Resize(nrgba, size, size, imaging.Linear)
	data := make([]float32, 3*size*size)
	plane := size * size
	for y := 0; y < size; y++ {
		for x := 0; x < size; x++ {
			c := resized.NRGBAAt(x, y)
			idx := y*size + x
			data[idx] = float32(c.R) / 255
			data[plane+idx] = float32(c.G) / 255
			data[2*plane+idx] = float32(c.B) / 255
		}
	}
	return data, w, h
}

func decodeRTDETR(
	labels []int64,
	boxes, scores []float32,
	labelShape, boxShape, scoreShape ort.Shape,
	names map[int]string,
	conf float64,
	ox, oy int,
) []Det {
	n := rtdetrCount(labelShape, boxShape, scoreShape, len(labels), len(boxes), len(scores))
	if n <= 0 {
		return nil
	}
	out := make([]Det, 0, n)
	for i := 0; i < n; i++ {
		score := float64(scores[i])
		if score < conf || !finite(score) {
			continue
		}
		base := i * 4
		if base+3 >= len(boxes) {
			break
		}
		x1 := float64(boxes[base]) + float64(ox)
		y1 := float64(boxes[base+1]) + float64(oy)
		x2 := float64(boxes[base+2]) + float64(ox)
		y2 := float64(boxes[base+3]) + float64(oy)
		if !finite(x1) || !finite(y1) || !finite(x2) || !finite(y2) {
			continue
		}
		clsID := 0
		if i < len(labels) {
			clsID = int(labels[i])
		}
		name := names[clsID]
		if name == "" {
			name = fmt.Sprintf("%d", clsID)
		}
		out = append(out, Det{
			Name:  name,
			Score: score,
			XYXY:  [4]float64{x1, y1, x2, y2},
			OBB:   xyxyToOBB(x1, y1, x2, y2),
		})
		if len(out) >= 3000 {
			break
		}
	}
	return out
}

func rtdetrCount(labelShape, boxShape, scoreShape ort.Shape, nLab, nBox, nScore int) int {
	// 常见 [1,N] / [1,N,4] / [1,N]
	n := 0
	if len(labelShape) >= 2 {
		n = int(labelShape[len(labelShape)-1])
	} else if len(labelShape) == 1 {
		n = int(labelShape[0])
	}
	if n <= 0 && len(scoreShape) >= 2 {
		n = int(scoreShape[len(scoreShape)-1])
	}
	if n <= 0 && len(boxShape) >= 2 {
		// [1,N,4] → N
		if len(boxShape) >= 3 && int(boxShape[len(boxShape)-1]) == 4 {
			n = int(boxShape[len(boxShape)-2])
		} else {
			n = int(boxShape[len(boxShape)-1]) / 4
		}
	}
	if nLab > 0 && (n <= 0 || n > nLab) {
		n = nLab
	}
	if nScore > 0 && n > nScore {
		n = nScore
	}
	if nBox/4 > 0 && n > nBox/4 {
		n = nBox / 4
	}
	if n < 0 {
		return 0
	}
	return n
}

func readOutputInt64(v ort.Value) ([]int64, ort.Shape, error) {
	if t, ok := v.(*ort.Tensor[int64]); ok {
		return t.GetData(), t.GetShape(), nil
	}
	if t, ok := v.(*ort.Tensor[int32]); ok {
		src := t.GetData()
		out := make([]int64, len(src))
		for i, x := range src {
			out[i] = int64(x)
		}
		return out, t.GetShape(), nil
	}
	// 少数导出把 labels 写成 float
	if t, ok := v.(*ort.Tensor[float32]); ok {
		src := t.GetData()
		out := make([]int64, len(src))
		for i, x := range src {
			out[i] = int64(math.Round(float64(x)))
		}
		return out, t.GetShape(), nil
	}
	return nil, nil, fmt.Errorf("RT-DETR labels 输出类型不支持")
}
