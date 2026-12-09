package scheme

import "testing"

func TestEffectiveConfidenceWhenLonger(t *testing.T) {
	sch := map[string]any{
		"defects": []any{
			map[string]any{"name": "Longer", "enable": true, "confidence": 0.39},
			map[string]any{
				"name":       "GlueResidue",
				"enable":     true,
				"confidence": 0.48,
				"confidence_when": []any{
					map[string]any{"when_name": "Longer", "confidence": 0.75},
				},
			},
		},
	}
	reported := ReportedNames([]NamedScore{
		{Name: "Longer", Score: 0.50},
		{Name: "GlueResidue", Score: 0.60},
	}, sch)
	if _, ok := reported["Longer"]; !ok {
		t.Fatal("expected Longer reported")
	}
	th, ok := EffectiveConfidence("GlueResidue", sch, reported)
	if !ok || th != 0.75 {
		t.Fatalf("boosted thr=%v ok=%v want 0.75", th, ok)
	}
	base, ok := EffectiveConfidence("GlueResidue", sch, map[string]struct{}{})
	if !ok || base != 0.48 {
		t.Fatalf("base thr=%v ok=%v want 0.48", base, ok)
	}

	boost := 0.75
	if JudgeBox("GlueResidue", 0.60, 0, 0, 10, 10, sch, 0.03, false, 10, 10, nil, &boost) != nil {
		t.Fatal("0.60 should drop under 0.75")
	}
	if JudgeBox("GlueResidue", 0.80, 0, 0, 10, 10, sch, 0.03, false, 10, 10, nil, &boost) == nil {
		t.Fatal("0.80 should keep under 0.75")
	}
}
