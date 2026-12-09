package main

import (
	"fmt"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"scanly/defects/predict_go/internal/config"
	"scanly/defects/predict_go/internal/cryptoenc"
	"scanly/defects/predict_go/internal/httpapi"
	"scanly/defects/predict_go/internal/infer"
	"scanly/defects/predict_go/internal/license"
	"scanly/defects/predict_go/internal/pipeline"
	"scanly/defects/predict_go/internal/scheme"
)

// 发布时用 -ldflags 注入；默认 ort-new（API24 / ORT≥1.24）、程序版本见 appVersion
var ortFlavor = "ort-new"
var appVersion = "dev"

func main() {
	log.SetFlags(log.LstdFlags)
	log.Printf("scanly-defects-go version=%s flavor=%s goos=%s goarch=%s", appVersion, ortFlavor, runtime.GOOS, runtime.GOARCH)
	root, err := config.FindRoot()
	if err != nil {
		log.Fatal(err)
	}
	cfg, err := config.Load(root)
	if err != nil {
		log.Fatal(err)
	}
	sch, err := scheme.Load(cfg.SchemePath)
	if err != nil {
		log.Fatalf("加载方案失败: %v", err)
	}
	svc := pipeline.New(cfg, sch)

	lic, st := license.LoadAndVerify(cfg.LicensePath)
	svc.LicenseOK = st.Valid
	svc.LicenseMsg = st.Msg
	svc.LocalGPUs = st.GPUsLocal
	svc.LicensedGPU = st.GPUsLicensed
	licModel := ""
	if lic != nil {
		licModel = strings.TrimSpace(lic.ModelID)
	}
	log.Printf("license valid=%v msg=%s model_id=%s path=%s", st.Valid, st.Msg, licModel, cfg.LicensePath)
	log.Printf("config infer_type=%s detect_enc=%s detect_meta=%s conf=%.3f iou=%.3f",
		cfg.InferType, cfg.ModelEncPath, cfg.DetectMetaPath, cfg.Conf, cfg.Iou)

	if st.Valid && lic != nil {
		if err := infer.EnsureORT(ortLib(cfg, root)); err != nil {
			log.Printf("ONNX Runtime 初始化失败: %v", err)
		} else {
			detectPath := cfg.ModelEncPath
			obbPath := cfg.OBBModelEncPath
			if config.NormalizeInferType(cfg.InferType) == "obb" && obbPath == "" && detectPath != "" {
				obbPath = detectPath
				detectPath = ""
			}
			var detectEng, obbEng *infer.Engine
			if detectPath != "" {
				eng, metaID, err := loadEncrypted(detectPath, cfg.DetectMetaPath, "detect", lic.AESKey, cfg, licModel)
				if err != nil {
					log.Printf("检测模型未加载: model_id=%s enc=%s err=%v", metaID, detectPath, err)
				} else {
					detectEng = eng
					log.Printf("已加载 detect model_id=%s kind=%s imgsz=%d enc=%s", metaID, eng.Kind(), eng.Imgsz(), detectPath)
				}
			}
			if obbPath != "" {
				eng, metaID, err := loadEncrypted(obbPath, cfg.OBBMetaPath, "obb", lic.AESKey, cfg, licModel)
				if err != nil {
					log.Printf("OBB模型未加载: model_id=%s enc=%s err=%v", metaID, obbPath, err)
				} else {
					obbEng = eng
					log.Printf("已加载 obb model_id=%s kind=%s imgsz=%d enc=%s", metaID, eng.Kind(), eng.Imgsz(), obbPath)
				}
			}
			svc.SetEngines(detectEng, obbEng)
		}
	}

	addr := fmt.Sprintf("%s:%d", cfg.Host, cfg.Port)
	log.Printf("scanly-defects-go 监听 %s （无 Gradio）", addr)
	if err := http.ListenAndServe(addr, httpapi.New(svc, st)); err != nil {
		log.Fatal(err)
	}
}

func ortLib(cfg config.Predict, root string) string {
	if strings.TrimSpace(cfg.ORTLibPath) != "" {
		return cfg.ORTLibPath
	}
	dir := defaultORTDir(root)
	for _, name := range defaultORTNames() {
		p := filepath.Join(dir, name)
		if fileExists(p) {
			return p
		}
	}
	return ""
}

// defaultORTDir：Linux/macOS 用 third_party/onnxruntime；Windows 用 third_party_win/onnxruntime。
func defaultORTDir(root string) string {
	if runtime.GOOS == "windows" {
		return filepath.Join(root, "third_party_win", "onnxruntime")
	}
	return filepath.Join(root, "third_party", "onnxruntime")
}

func defaultORTNames() []string {
	switch runtime.GOOS {
	case "windows":
		return []string{"onnxruntime.dll"}
	case "darwin":
		return []string{"libonnxruntime.dylib"}
	default:
		return []string{"libonnxruntime.so"}
	}
}

func loadEncrypted(encPath, metaPath, task string, key []byte, cfg config.Predict, licenseModelID string) (*infer.Engine, string, error) {
	meta, metaErr := infer.LoadMeta(metaPath)
	metaID := strings.TrimSpace(meta.ModelID)
	if metaErr != nil {
		meta = infer.Meta{Task: task, Imgsz: 640}
		metaID = ""
		log.Printf("meta 未读到 path=%s err=%v（仍尝试解密）", metaPath, metaErr)
	} else {
		log.Printf("准备加载 model_id=%s task=%s kind=%s imgsz=%d meta=%s",
			metaID, meta.Task, meta.Kind, meta.Imgsz, metaPath)
		if licenseModelID != "" && metaID != "" && licenseModelID != metaID {
			log.Printf("警告: license.model_id=%s 与 meta.model_id=%s 不一致，解密很可能失败，请用该版 key 重签 license",
				licenseModelID, metaID)
		}
	}
	blob, err := os.ReadFile(encPath)
	if err != nil {
		return nil, metaID, err
	}
	plain, err := cryptoenc.Decrypt(blob, key)
	if err != nil {
		return nil, metaID, err
	}
	if strings.TrimSpace(meta.Task) == "" {
		meta.Task = task
	}
	// kind 以 meta 为准（rtdetr / yolo）；空则 NewEngine 按 ONNX 输入名探测
	eng, err := infer.NewEngine(plain, meta, cfg.Device, cfg.Conf, cfg.Iou, cfg.TrtEngineCachePath, cfg.TrtFP16())
	if err != nil {
		return nil, metaID, err
	}
	return eng, metaID, nil
}

func fileExists(p string) bool {
	st, err := os.Stat(p)
	return err == nil && !st.IsDir()
}
