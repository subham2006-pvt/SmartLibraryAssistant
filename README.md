# Smart Library Assistant

A modular, lightweight Streamlit dashboard designed to streamline small-to-medium library operations. This assistant bridges physical inventory with digital tracking by offering an automated book cover scanner (via OpenCV and Tesseract OCR), a local contextual document search engine (via a localized FAISS vector store), and a predictive demand forecasting module utilizing mathematical regression analysis.

The goal of this project is to turn chaotic physical assets into searchable digital records while giving library administrators a data-driven approach to tracking book circulation and shortages.

---

## Technical Architecture & Core Workflows

The application handles operations through a split-screen workspace interface:

### 1. Vision & QA Engine (Image Ingestion & RAG)
* **The Challenge with Book Covers:** Standard document OCR fails on book covers due to stylized typography, vertical layouts, and complex background graphic layers. 
* **The Multi-Pass CV Pipeline:** To resolve this, the image ingestion layer uses OpenCV to upscale the incoming file by $2\times$ via high-fidelity cubic interpolation. It splits the workflow into three simultaneous image filter tracks: a raw color matrix pass, a standard grayscale pass, and an high-contrast adaptive Gaussian/Otsu binarization pass.
* **Sparse Text Targeting:** Tesseract is executed with the explicit configuration flag `--psm 11` (Sparse Text Mode), instructing the engine to look for disconnected chunks of text anywhere across the image layout. 
* **Human-in-the-Loop Override:** If a title font is too abstract and a letter gets misspelled, interactive UI input fields populate right below the preview, letting you verify or completely type over the detected strings by hand before committing it to memory.
* **Retrieval-Augmented Generation (RAG):** The verified Title and Author string arrays are combined with the user's natural language question and routed through `DeterministicFakeEmbedding` vector search logic. This queries the active in-memory **FAISS database index** to retrieve the exact matching string from your rule sets instantly.

### 2. Demand Forecaster Dashboard (Analytics & Inventory Control)
* **Dynamic Content Loading:** Rather than hardcoding data options, the dropdown menus in this tab scan your local historical dataset to dynamically generate tracking options on the fly.
* **Linear Regression Simulation:** The inference engine deserializes a pre-packaged predictive weight matrix file (`demand_model.pkl`). It parses the title lengths and baseline loan frequency vectors through a linear function to compute a real-time circulation score scaled from 0 to 100.
* **Automated Stock Level Alerts:** If a book’s computed circulation volume crosses a threshold of 70/100, the app overrides standard reporting metrics to display a prominent critical warning card, calculating recommended physical book restock requirements.

---

## Project Directory Map

A typical setup deployment should mirror the following directory structure:
```text
SmartLibraryAssistant/
│
├── app.py                  # Main Streamlit UI layout and backend processing routes
├── generate_data.py         # Automation script to quickly populate 1,000 baseline items
│
├── library_rules.txt       # Unstructured local text rules file (RAG Knowledge Source)
├── historical_loans.csv     # Tabular past loan volume performance statistics
├── demand_model.pkl         # Serialized linear model parameter weights file
│
├── .gitignore              # Tells git to keep large virtual files out of the repository
└── README.md               # Documentation file (This document)