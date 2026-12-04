package infer

import "testing"

func TestDecodeRTDETR(t *testing.T) {
	labels := []int64{0, 1, 2}
	boxes := []float32{
		10, 20, 30, 40,
		100, 110, 120, 130,
		1, 2, 3, 4,
	}
	scores := []float32{0.9, 0.2, 0.8}
	names := map[int]string{0: "GlueSeam", 1: "Tackless", 2: "GlueGap"}
	dets := decodeRTDETR(labels, boxes, scores, nil, nil, nil, names, 0.5, 5, 7)
	if len(dets) != 2 {
		t.Fatalf("want 2 dets, got %d", len(dets))
	}
	if dets[0].Name != "GlueSeam" || dets[0].XYXY[0] != 15 {
		t.Fatalf("first det mismatch: %+v", dets[0])
	}
	if dets[1].Name != "GlueGap" {
		t.Fatalf("second name=%s", dets[1].Name)
	}
}

func TestNormalizeKind(t *testing.T) {
	if normalizeKind("rtdetrv2") != kindRTDETR {
		t.Fatal("rtdetrv2")
	}
	if normalizeKind("yolo") != kindYOLO {
		t.Fatal("yolo")
	}
	if normalizeKind("detect") != "" {
		t.Fatal("detect should probe")
	}
}
