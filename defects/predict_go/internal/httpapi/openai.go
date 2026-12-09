package httpapi

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"

	"scanly/defects/predict_go/internal/config"
)

type chatCompletionRequest struct {
	Model     string `json:"model"`
	InferType any    `json:"infer_type"`
	Messages  []struct {
		Role    string `json:"role"`
		Content any    `json:"content"`
	} `json:"messages"`
}

func (s *Server) chatCompletions(w http.ResponseWriter, r *http.Request) {
	raw, err := io.ReadAll(r.Body)
	if err != nil {
		writeChatErr(w, "scanly-defects", "请求body必须是JSON")
		return
	}
	var req chatCompletionRequest
	if err := json.Unmarshal(raw, &req); err != nil {
		writeChatErr(w, "scanly-defects", "请求body必须是JSON")
		return
	}
	model := strings.TrimSpace(req.Model)
	if model == "" {
		model = "scanly-defects"
	}

	imageURL, err := extractLastImageURL(req.Messages)
	if err != nil {
		writeChatErr(w, model, err.Error())
		return
	}
	imgBytes, suffix, err := decodeImageURL(imageURL)
	if err != nil {
		writeChatErr(w, model, err.Error())
		return
	}

	tmp, err := os.CreateTemp("", "scanly-chat-*"+suffix)
	if err != nil {
		writeChatErr(w, model, "读取图片异常")
		return
	}
	tmpPath := tmp.Name()
	defer func() {
		_ = tmp.Close()
		_ = os.Remove(tmpPath)
	}()
	if _, err := tmp.Write(imgBytes); err != nil {
		writeChatErr(w, model, "读取图片异常")
		return
	}
	_ = tmp.Close()

	extras := map[string]any{}
	if req.InferType != nil && strings.TrimSpace(fmt.Sprint(req.InferType)) != "" {
		extras["infer_type"] = req.InferType
	}
	kind := config.NormalizeInferType(fmt.Sprint(extras["infer_type"]))
	if extras["infer_type"] == nil || strings.TrimSpace(fmt.Sprint(extras["infer_type"])) == "" {
		kind = ""
	} else if kind == "" {
		writeChatErr(w, model, "不支持的推理类型")
		return
	}
	if kind == "" {
		ready := s.svc.Readiness()
		if ok, _ := ready["ready"].(bool); !ok {
			if msg, _ := ready["msg"].(string); strings.Contains(msg, "许可") || strings.Contains(msg, "GPU") {
				writeChatErr(w, model, msg)
				return
			}
		}
	} else if !s.svc.Ready(kind) {
		if !s.svc.LicenseOK {
			writeChatErr(w, model, s.svc.LicenseMsg)
			return
		}
		if kind == "obb" {
			writeChatErr(w, model, "OBB模型未加载")
			return
		}
		writeChatErr(w, model, "检测模型未加载")
		return
	}

	cameras := []map[string]any{
		{"camera": "ch1", "images": []any{tmpPath}},
	}
	result, err := s.svc.PredictCameras(cameras, extras)
	if err != nil {
		s.stats.addErr()
		msg := err.Error()
		if strings.Contains(msg, "不存在") || strings.Contains(msg, "解码") || strings.Contains(msg, "图片") {
			msg = "读取图片异常"
		}
		writeChatErr(w, model, msg)
		return
	}
	s.stats.addOK(1, asFloat(result["elapsed_ms"]))
	writeJSON(w, 200, wrapChatCompletion(model, result))
}

func writeChatErr(w http.ResponseWriter, model, msg string) {
	writeJSON(w, 200, wrapChatCompletion(model, map[string]any{"code": 500, "msg": msg}))
}

func wrapChatCompletion(model string, predict any) map[string]any {
	content, err := json.Marshal(predict)
	if err != nil {
		content = []byte(`{"code":500,"msg":"序列化失败"}`)
	}
	id := fmt.Sprintf("chatcmpl-%d", time.Now().UnixNano())
	return map[string]any{
		"id":     id,
		"object": "chat.completion",
		"model":  model,
		"choices": []map[string]any{
			{
				"index": 0,
				"message": map[string]any{
					"role":    "assistant",
					"content": string(content),
				},
				"finish_reason": "stop",
			},
		},
		"usage": map[string]any{
			"prompt_tokens":     0,
			"completion_tokens": 0,
			"total_tokens":      0,
		},
	}
}

func extractLastImageURL(messages []struct {
	Role    string `json:"role"`
	Content any    `json:"content"`
}) (string, error) {
	last := ""
	for _, msg := range messages {
		parts, ok := msg.Content.([]any)
		if !ok {
			continue
		}
		for _, part := range parts {
			m, ok := part.(map[string]any)
			if !ok {
				continue
			}
			ptype, _ := m["type"].(string)
			if ptype != "" && ptype != "image_url" {
				continue
			}
			switch img := m["image_url"].(type) {
			case string:
				if strings.TrimSpace(img) != "" {
					last = strings.TrimSpace(img)
				}
			case map[string]any:
				if u, _ := img["url"].(string); strings.TrimSpace(u) != "" {
					last = strings.TrimSpace(u)
				}
			}
		}
	}
	if last == "" {
		return "", fmt.Errorf("messages 中缺少图片")
	}
	return last, nil
}

func decodeImageURL(url string) ([]byte, string, error) {
	text := strings.TrimSpace(url)
	if text == "" {
		return nil, "", fmt.Errorf("缺少图片")
	}
	if strings.HasPrefix(strings.ToLower(text), "data:") {
		comma := strings.Index(text, ",")
		if comma < 0 {
			return nil, "", fmt.Errorf("图片 base64 无法解码")
		}
		meta := text[:comma]
		payload := text[comma+1:]
		if !strings.Contains(strings.ToLower(meta), ";base64") {
			return nil, "", fmt.Errorf("图片须为 data URL 或 http(s) 地址")
		}
		data, err := base64.StdEncoding.DecodeString(payload)
		if err != nil {
			data, err = base64.RawStdEncoding.DecodeString(payload)
		}
		if err != nil {
			return nil, "", fmt.Errorf("图片 base64 无法解码")
		}
		if len(data) == 0 {
			return nil, "", fmt.Errorf("图片为空")
		}
		return data, suffixFromDataMeta(meta), nil
	}
	if strings.HasPrefix(text, "http://") || strings.HasPrefix(text, "https://") {
		client := &http.Client{Timeout: 60 * time.Second}
		resp, err := client.Get(text)
		if err != nil {
			return nil, "", fmt.Errorf("下载图片失败")
		}
		defer resp.Body.Close()
		if resp.StatusCode >= 400 {
			return nil, "", fmt.Errorf("下载图片失败")
		}
		data, err := io.ReadAll(resp.Body)
		if err != nil || len(data) == 0 {
			return nil, "", fmt.Errorf("下载图片失败")
		}
		ctype := resp.Header.Get("Content-Type")
		return data, suffixFromMIME(ctype), nil
	}
	return nil, "", fmt.Errorf("图片须为 data URL 或 http(s) 地址")
}

func suffixFromDataMeta(meta string) string {
	lower := strings.ToLower(meta)
	switch {
	case strings.Contains(lower, "image/png"):
		return ".png"
	case strings.Contains(lower, "image/bmp"):
		return ".bmp"
	case strings.Contains(lower, "image/webp"):
		return ".webp"
	case strings.Contains(lower, "image/gif"):
		return ".gif"
	default:
		return ".jpg"
	}
}

func suffixFromMIME(mime string) string {
	return suffixFromDataMeta("data:" + mime)
}
