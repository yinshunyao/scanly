package infer

import (
	"sort"
	"testing"

	"scanly/defects/predict_go/internal/config"
)

func det(name string, score float64, xyxy [4]float64) Det {
	return Det{
		Name:  name,
		Score: score,
		XYXY:  xyxy,
		OBB:   xyxyToOBB(xyxy[0], xyxy[1], xyxy[2], xyxy[3]),
	}
}

func f64(v float64) *float64 { return &v }

func TestTapeSuppressesGlueRegardlessOfScore(t *testing.T) {
	boxes := []Det{
		det("GlueResidue", 0.90, [4]float64{0, 0, 10, 10}),
		det("ResidualTape", 0.12, [4]float64{1, 1, 9, 9}),
		det("GlueResidue", 0.80, [4]float64{50, 50, 60, 60}),
	}
	cfg := config.PostProcess{
		SuppressByClass: &config.SuppressByClass{
			Enable: true,
			Rules: []config.SuppressRule{{
				Suppress: "GlueResidue",
				By:       "ResidualTape",
				IoU:      f64(0.3),
				IoS:      f64(0.65),
				ByConf:   f64(0.10),
			}},
		},
	}
	out := ApplyPostProcess(boxes, 0.45, cfg)
	names := make([]string, 0, len(out))
	for _, b := range out {
		names = append(names, b.Name)
	}
	sort.Strings(names)
	want := []string{"GlueResidue", "ResidualTape"}
	if len(names) != 2 || names[0] != want[0] || names[1] != want[1] {
		t.Fatalf("names=%v want %v", names, want)
	}
	okFar := false
	for _, b := range out {
		if b.Name == "GlueResidue" && b.XYXY[0] == 50 {
			okFar = true
		}
	}
	if !okFar {
		t.Fatal("far GlueResidue should remain")
	}
}

func TestCrossClassWTAKeepsHigherScore(t *testing.T) {
	boxes := []Det{
		det("GlueGap", 0.80, [4]float64{0, 0, 10, 10}),
		det("GlueResidue", 0.40, [4]float64{1, 1, 9, 9}),
		det("ClampGlue", 0.70, [4]float64{100, 100, 110, 110}),
		det("GlueSeam", 0.65, [4]float64{101, 101, 109, 109}),
	}
	cfg := config.PostProcess{
		CrossClassSuppress: &config.CrossClassSuppress{
			Enable:   true,
			IoU:      f64(0.3),
			IoS:      f64(0.65),
			ScoreGap: f64(0.0),
			Pairs: [][]string{
				{"GlueGap", "GlueResidue"},
				{"ClampGlue", "GlueResidue"},
			},
		},
	}
	out := ApplyPostProcess(boxes, 0.45, cfg)
	names := map[string]bool{}
	for _, b := range out {
		names[b.Name] = true
	}
	if names["GlueResidue"] {
		t.Fatalf("GlueResidue should be suppressed: %v", names)
	}
	if !names["GlueGap"] || !names["ClampGlue"] || !names["GlueSeam"] {
		t.Fatalf("expected GlueGap/ClampGlue/GlueSeam kept: %v", names)
	}
}

func TestDisabledRulesNoop(t *testing.T) {
	boxes := []Det{
		det("GlueResidue", 0.5, [4]float64{0, 0, 5, 5}),
		det("ResidualTape", 0.5, [4]float64{0, 0, 5, 5}),
	}
	cfg := config.PostProcess{
		SuppressByClass: &config.SuppressByClass{
			Enable: false,
			Rules: []config.SuppressRule{{
				Suppress: "GlueResidue",
				By:       "ResidualTape",
			}},
		},
		CrossClassSuppress: &config.CrossClassSuppress{
			Enable: false,
			Pairs:  [][]string{{"ResidualTape", "GlueResidue"}},
		},
	}
	out := ApplyPostProcess(boxes, 0.45, cfg)
	if len(out) != 2 {
		t.Fatalf("len=%d want 2", len(out))
	}
}

func TestSameClassMergeTakesIntersectionAndMaxScore(t *testing.T) {
	boxes := []Det{
		det("GlueSeam", 0.6, [4]float64{0, 0, 10, 10}),
		det("GlueSeam", 0.9, [4]float64{2, 2, 12, 12}),
	}
	ior := 0.65
	out := NMSWithIoR(boxes, 0.45, &ior)
	if len(out) != 1 {
		t.Fatalf("len=%d want 1", len(out))
	}
	if out[0].Score != 0.9 {
		t.Fatalf("score=%v want 0.9", out[0].Score)
	}
	// 交集 [2,2,10,10]
	want := [4]float64{2, 2, 10, 10}
	if out[0].XYXY != want {
		t.Fatalf("xyxy=%v want %v", out[0].XYXY, want)
	}
}
