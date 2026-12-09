package httpapi

import (
	"log"
	"sync"
	"time"
)

// predictStats 窗口内推理统计；每分钟打一行，避免逐请求刷屏。
type predictStats struct {
	mu          sync.Mutex
	reqs        int64
	images      int64
	errs        int64
	sumElapsed  float64
	windowStart time.Time
}

func newPredictStats() *predictStats {
	st := &predictStats{windowStart: time.Now()}
	go st.loop()
	return st
}

func (st *predictStats) addOK(images int, elapsedMs float64) {
	if images < 0 {
		images = 0
	}
	st.mu.Lock()
	st.reqs++
	st.images += int64(images)
	if elapsedMs > 0 {
		st.sumElapsed += elapsedMs
	}
	st.mu.Unlock()
}

func (st *predictStats) addErr() {
	st.mu.Lock()
	st.errs++
	st.mu.Unlock()
}

func (st *predictStats) loop() {
	t := time.NewTicker(time.Minute)
	defer t.Stop()
	for range t.C {
		st.flush()
	}
}

func (st *predictStats) flush() {
	st.mu.Lock()
	reqs := st.reqs
	images := st.images
	errs := st.errs
	sumElapsed := st.sumElapsed
	start := st.windowStart
	st.reqs = 0
	st.images = 0
	st.errs = 0
	st.sumElapsed = 0
	st.windowStart = time.Now()
	st.mu.Unlock()

	if reqs == 0 && errs == 0 {
		log.Printf("stats/1m idle")
		return
	}
	elapsedWall := time.Since(start).Seconds()
	if elapsedWall <= 0 {
		elapsedWall = 60
	}
	meanMs := 0.0
	if reqs > 0 {
		meanMs = sumElapsed / float64(reqs)
	}
	fps := float64(images) / elapsedWall
	log.Printf(
		"stats/1m reqs=%d images=%d errs=%d mean_elapsed_ms=%.1f whole_fps=%.2f wall_s=%.1f",
		reqs, images, errs, meanMs, fps, elapsedWall,
	)
}
