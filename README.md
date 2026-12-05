# AgriSight Parallel Vision Engine

A multi-stage aerial crop health detection and edge-mapping pipeline built with **C++17** and **OpenMP**, paired with a **Python** benchmarking suite and an interactive web telemetry console.

---

## Overview

High-resolution agricultural drone imagery requires heavy neighborhood convolution and per-pixel spectral analysis across millions of pixels per frame. Processing these workloads sequentially on a single CPU core introduces significant latency.

**AgriSight** accelerates a three-stage computer vision pipeline across multi-core CPUs using OpenMP data parallelism, thread-safe reductions, and cache-aligned memory access, achieving up to **4.87x speedup** on 8 threads while guaranteeing **100% exact pixel-count parity** with the serial baseline.

---

## Processing Pipeline

1. **Stage 1 — Parallel 3×3 Gaussian Blur (Noise Reduction)**
   * Applies a 3×3 weighted smoothing kernel across RGB channels to suppress sensor noise prior to vegetation indexing.
   * Parallelized across 2D spatial coordinates using `#pragma omp parallel for collapse(2) schedule(static)`.

2. **Stage 2 — Excess Green Index ($\text{ExG}$) Health Classification**
   * Evaluates $\text{ExG} = 2G - R - B$ per pixel to segment crop health without near-infrared sensors:
     * **Healthy Lush Crop ($\text{ExG} > 45$):** Mapped to bright green (`#00E640`).
     * **Stressed / Dry Crop ($20 < \text{ExG} \le 45$):** Mapped to yellow (`#FFD600`) to flag irrigation or nutrient needs.
     * **Soil / Sky / Non-Crop ($\text{ExG} \le 20$):** Rendered in dimmed grayscale.
   * Uses OpenMP `reduction(+:healthy, stressed, soil)` to accumulate global class counts without race conditions.

3. **Stage 3 — Parallel 3×3 Sobel Edge Detection**
   * Computes horizontal ($G_x$) and vertical ($G_y$) intensity gradients ($\sqrt{G_x^2 + G_y^2}$) to extract furrow boundaries and crop row geometry.

---

## Benchmark Highlights

Tested on a 20-frame batch of **`3497 × 1960`** aerial imagery (~6.85 million pixels per frame):

| Configuration | Execution Time | Speedup | Parallel Efficiency |
| :--- | :---: | :---: | :---: |
| **1 Thread (Serial Baseline)** | 7.0520s | 1.00x | 100.0% |
| **2 Threads** | 4.8860s | 1.44x | 72.2% |
| **4 Threads** | 2.6180s | 2.69x | 67.3% |
| **8 Threads (`static`)** | **1.4480s** | **4.87x** | **60.9%** |

### Scheduling Policy Comparison (8 Threads)
* **`schedule(static)`:** `1.4480s` — Optimal for uniform per-pixel workloads with minimal synchronization overhead.
* **`schedule(guided)`:** `1.4440s` — Comparable to static via adaptive chunk sizing.
* **`schedule(dynamic, 16)`:** `1.8280s` — Higher runtime due to dynamic queue contention across uniform pixels.

---

## Project Structure

```text
Parallel Computing/
├── crop_openmp.cpp          # Core C++17 & OpenMP multi-stage vision and benchmark engine
├── crop_openmp.exe          # Compiled executable binary
├── stb_image.h              # Header-only image loader
├── stb_image_write.h        # Header-only image writer
├── server.py                # Local HTTP server handling image uploads and live execution
├── plot_results.py          # Matplotlib script generating 4-panel scaling & scheduling charts
├── index.html               # Interactive web dashboard with Before/After split-screen slider
├── field.jpg                # Default aerial field input image
├── uploaded_field.jpg       # Latest user-uploaded input image
├── crop_health_map.jpg      # Stage 2 ExG classification output
├── crop_edges.jpg           # Stage 3 Sobel edge detection output
├── results.json             # Latest telemetry metrics consumed by the frontend
├── benchmark_results.csv    # Thread scalability logs (1, 2, 4, 8 threads)
├── scheduling_results.csv   # OpenMP scheduling policy logs (static, dynamic, guided)
└── performance_charts.png   # Rendered 4-panel benchmark visualization
```

---

## Prerequisites

* **C++ Compiler:** GCC / MinGW-w64 (`g++` with OpenMP support)
* **Python 3.10+** with the following packages:
  ```bash
  pip install pandas matplotlib pillow
  ```

---

## Quick Start

### 1. Compile the C++ OpenMP Engine
```bash
g++ -O2 -fopenmp crop_openmp.cpp -o crop_openmp.exe
```
*(On Linux/macOS, compile with `-o crop_openmp` and update the binary path in `server.py`.)*

### 2. Run Standalone CLI Benchmark (Optional)
```bash
./crop_openmp.exe field.jpg
python plot_results.py
```

### 3. Launch the Interactive Web Dashboard
```bash
python server.py
```
Open **`http://localhost:8000`** in your browser to inspect the split-screen segmentation slider, upload custom aerial field images (`.jpg`, `.png`, `.webp`, `.avif`), and view live OpenMP telemetry.
