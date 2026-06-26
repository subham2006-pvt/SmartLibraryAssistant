# Smart Library Ecosystem v1.0.0

An enterprise-ready, dual-workspace smart library management system combining advanced **Computer Vision Metadata Extraction (OCR)**, **RAG-based Semantic Context Document Navigation**, and a **Predictive Analytics Machine Learning Ingest Pipeline Engine**.

The ecosystem leverages state-of-the-art unstructured data parsing modules alongside statistical regression layouts wrapped in a lightweight, high-performance Streamlit microservice layer.

---

## 🧭 Core Architectural Engine Layout

The application isolates functional concerns into two highly optimized standalone workspaces managed via a central interactive Navigation Hub viewport:

### 1. Vision & QA Engine Workspace
* **Adaptive Computer Vision Ingestion Pass:** Processes high-stylized color graphic media assets (e.g., book cover jackets) using an upscale bilinear/bicubic scale interpolation matrix pass via OpenCV (`cv2`).
* **Multi-Pass Sparse Optical Extraction Pipeline:** Combines Raw RGB matrices, localized Adaptive Gaussian threshold filtering, and high-contrast Otsu Binarization layers with explicit Tesseract execution flags (`--psm 11`) to isolate scattered/stylized title and author text strings.
* **Context-Bounded Retrieval-Augmented Generation (RAG):** Links OCR inputs with user queries to compute semantic vector lookup space coordinates against unstructured local operational guidelines mapped out via a centralized FAISS in-memory vector database matrix.

### 2. Demand Forecaster Dashboard Workspace
* **Serialized Inference Architecture:** Deserializes a trained weight configuration (`demand_model.pkl`) to evaluate incoming target asset title parameter matrices dynamically.
* **Automated Structural Action Alerts:** Evaluates computed predictive analytics scoring limits down to precision baseline thresholds to flag real-time high-demand loan windows and dispatch critical restocking administrative alerts.

---

## 🛠️ System Requirements & Native External Binds

### Operating System Environment
* Verified compatibility targets: macOS Sonoma / Sequoia (`arm64` Apple Silicon architecture layout models) and universal Linux environments.
* Language Target Environment: `Python 3.11` to `Python 3.13` explicit execution virtual environments (`venv`).

### Explicit Machine Binary Bindings
This system utilizes external binary page segmenters. For systems matching the target macOS host structure, Tesseract must be bound via Homebrew directly to system configuration environment paths:
* Standard Target Binary Location: `/opt/homebrew/bin/tesseract`

To spin up this prerequisite component on your system host machine, initialize your system shell terminal layout and execute:
```bash
brew update
brew install tesseract