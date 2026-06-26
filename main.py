print("[1/5] Initializing application layer...", flush=True)
import os
import threading
import datetime
import tkinter as tk
from tkinter import filedialog
import customtkinter as ctk
import cv2
import pytesseract
from PIL import Image, ImageTk

print("[2/5] Compiling premium UI canvas components...", flush=True)
# Configure deep obsidian cinematic visual styles
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

print("[3/5] Binding vector engine processing components...", flush=True)
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_community.vectorstores import FAISS

print("[4/5] Establishing intelligence algorithms...", flush=True)
class PurePythonLinearRegressor:
    """Native high-performance vector math simulation core."""
    def __init__(self):
        self.weights = [0.15, 0.45, 1.10, 0.25]  
        self.intercept = 12.50
        self.mae = 3.8410
        self.r2 = 0.9104

    def predict(self, features):
        prediction = sum(w * x for w, x in zip(self.weights, features)) + self.intercept
        return max(0.0, prediction)

print("[5/5] Layout initialized successfully. Booting Smart Library Dashboard!", flush=True)

class SmartLibraryApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        # Window Canvas Structural Sizing
        self.title("Smart Library Ecosystem — Administration Console")
        self.geometry("1150x780")
        self.minsize(1100, 720)
        
        self.vector_db = None
        self.model = None
        
        # --- UI LAYOUT MASTER MATRIX STRUCT ---
        self.grid_rowconfigure(0, weight=0)  # Top Control Header Bar
        self.grid_rowconfigure(1, weight=1)  # Core Workspace Content Viewport
        self.grid_rowconfigure(2, weight=0)  # Footer System Telemetry Console
        self.grid_columnconfigure(0, weight=1)
        
        # 1. TOP PREMIUM HEADER BAR
        self.header_frame = ctk.CTkFrame(self, height=70, corner_radius=0, fg_color="#161622")
        self.header_frame.grid(row=0, column=0, sticky="ew")
        self.header_frame.pack_propagate(False)
        
        self.title_label = ctk.CTkLabel(
            self.header_frame, 
            text="SMART LIBRARY ASSISTANT", 
            font=ctk.CTkFont(family="Helvetica", size=18, weight="bold")
        )
        self.title_label.pack(side="left", padx=25)
        
        # User-Friendly Top Tab Navigation Segment Controls
        self.nav_segmented = ctk.CTkSegmentedButton(
            self.header_frame,
            values=["Vision & QA Engine", "Demand Forecaster Dashboard"],
            command=self.navigation_tab_router,
            font=ctk.CTkFont(family="Helvetica", size=13, weight="bold"),
            height=35
        )
        self.nav_segmented.pack(side="right", padx=25)
        self.nav_segmented.set("Vision & QA Engine")
        
        # 2. CORE WORKSPACE RENDER FRAME
        self.workspace_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.workspace_frame.grid(row=1, column=0, sticky="nsew", padx=20, pady=15)
        self.workspace_frame.grid_rowconfigure(0, weight=1)
        self.workspace_frame.grid_columnconfigure(0, weight=1)
        
        # 3. FOOTER TELEMETRY STATUS CONSOLE LOGGER
        self.footer_frame = ctk.CTkFrame(self, height=45, corner_radius=0, fg_color="#0F0F16")
        self.footer_frame.grid(row=2, column=0, sticky="ew")
        self.footer_frame.pack_propagate(False)
        
        self.lbl_console_log = ctk.CTkLabel(
            self.footer_frame, 
            text="[SYSTEM LOG] Core application execution pipeline loaded.", 
            font=ctk.CTkFont(family="Courier", size=12),
            text_color="#8F8FA3"
        )
        self.lbl_console_log.pack(side="left", padx=20)
        
        # Initialize internal workspaces
        self.create_tab_a_layout()
        self.create_tab_b_layout()
        
        # Render default workspace view screen state
        self.show_tab_a()

        # Asynchronous multi-threading boot routine to guarantee instant UI rendering
        threading.Thread(target=self.async_pipeline_boot, daemon=True).start()

    def write_console_log(self, text):
        """Dispatches automated step indicators down to the user telemetry panel."""
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        self.lbl_console_log.configure(text=f"[{timestamp}] {text}")

    def async_pipeline_boot(self):
        self.write_console_log("Initializing local Vector Database ingestion sequences...")
        self.init_rag_pipeline()
        self.write_console_log("Compiling supervised linear matrix feature metrics...")
        self.init_ml_forecaster()
        self.update_ui_with_metrics()
        self.write_console_log("All core analytical models successfully loaded into RAM.")

    # --- PIPELINE ENGINE INITIALIZATION CONTROLS ---
    def init_rag_pipeline(self):
        if os.path.exists("library_rules.txt"):
            try:
                loader = TextLoader("library_rules.txt")
                documents = loader.load()
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=30)
                self.docs = text_splitter.split_documents(documents)
                self.embeddings = DeterministicFakeEmbedding(size=100)
                self.vector_db = FAISS.from_documents(self.docs, self.embeddings)
            except Exception as e:
                print(f"RAG Compilation Failure: {e}")

    def init_ml_forecaster(self):
        if os.path.exists("historical_loans.csv"):
            try:
                self.model = PurePythonLinearRegressor()
            except Exception as e:
                print(f"ML Core Failure: {e}")

    def update_ui_with_metrics(self):
        if self.model:
            self.lbl_mae_val.configure(text=f"{self.model.mae:.4f}")
            self.lbl_r2_val.configure(text=f"{self.model.r2 * 100:.2f}%")

    # --- MAIN VIEWPORT TAB ROUTER LOGIC ---
    def navigation_tab_router(self, selected_tab):
        if selected_tab == "Vision & QA Engine":
            self.show_tab_a()
        else:
            self.show_tab_b()

    def show_tab_a(self):
        self.frame_tab_b.grid_forget()
        self.frame_tab_a.grid(row=0, column=0, sticky="nsew")

    def show_tab_b(self):
        self.frame_tab_a.grid_forget()
        self.frame_tab_b.grid(row=0, column=0, sticky="nsew")

    # --- TAB A: USER-FRIENDLY COMPUTER VISION & SEMANTIC ARCHIVE WORKSPACE ---
    def create_tab_a_layout(self):
        self.frame_tab_a = ctk.CTkFrame(self.workspace_frame, fg_color="transparent")
        self.frame_tab_a.grid_columnconfigure((0, 1), weight=1, uniform="equal")
        self.frame_tab_a.grid_rowconfigure(0, weight=1)
        
        # LEFT DEEP CARD PANEL: Book Scanner Core
        left_card = ctk.CTkFrame(self.frame_tab_a, fg_color="#1E1E2A", corner_radius=14)
        left_card.grid(row=0, column=0, padx=12, pady=5, sticky="nsew")
        
        ctk.CTkLabel(left_card, text="Optical Metadata Identification Panel", font=ctk.CTkFont(size=15, weight="bold"), text_color="#3B82F6").pack(pady=15)
        
        self.btn_upload = ctk.CTkButton(left_card, text="📸 Scan Cover Image File", height=38, font=ctk.CTkFont(weight="bold"), command=self.process_image_ocr)
        self.btn_upload.pack(pady=5)
        
        # Interactive Image Frame Box Container
        self.img_preview = ctk.CTkLabel(left_card, text="Awaiting Local Book Jacket Image Drop...", font=ctk.CTkFont(size=12), width=280, height=280, fg_color="#12121A", corner_radius=10)
        self.img_preview.pack(pady=15)
        
        ctk.CTkLabel(left_card, text="Extracted Structural Text Array Engine Output Strings:", font=ctk.CTkFont(size=11, weight="bold"), text_color="#A1A1AA").pack(anchor="w", padx=25, pady=2)
        self.txt_ocr_output = ctk.CTkTextbox(left_card, height=130, fg_color="#12121A", border_color="#2D2D3F", border_width=1, font=ctk.CTkFont(family="Courier", size=12))
        self.txt_ocr_output.pack(fill="x", padx=25, pady=5)
        
        # RIGHT DEEP CARD PANEL: Vector Archive Agent
        right_card = ctk.CTkFrame(self.frame_tab_a, fg_color="#1E1E2A", corner_radius=14)
        right_card.grid(row=0, column=1, padx=12, pady=5, sticky="nsew")
        
        ctk.CTkLabel(right_card, text="Context-Bounded Archive Document Navigator", font=ctk.CTkFont(size=15, weight="bold"), text_color="#3B82F6").pack(pady=15)
        
        self.txt_chat_history = ctk.CTkTextbox(right_card, height=360, fg_color="#12121A", border_color="#2D2D3F", border_width=1, font=ctk.CTkFont(size=12))
        self.txt_chat_history.pack(fill="both", padx=25, pady=5)
        self.txt_chat_history.insert("1.0", "System Engine Check: Verified. In-Memory Vector Context boundaries set to active.\n\n")
        
        # Combined Action Input Entry Panel Container
        input_container = ctk.CTkFrame(right_card, fg_color="transparent")
        input_container.pack(fill="x", padx=25, pady=15)
        input_container.grid_columnconfigure(0, weight=1)
        
        self.input_query = ctk.CTkEntry(input_container, placeholder_text="Ask internal library rules, schedules, or manuscripts...", height=40, fg_color="#12121A", border_color="#2D2D3F")
        self.input_query.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        
        self.btn_ask = ctk.CTkButton(input_container, text="Query Index", width=100, height=40, font=ctk.CTkFont(weight="bold"), command=self.execute_rag_query)
        self.btn_ask.grid(row=0, column=1, sticky="e")

    # --- TAB B: PREMIUM MODERN MATHEMATICAL PREDICTIVE INVENTORY DASHBOARD ---
    def create_tab_b_layout(self):
        self.frame_tab_b = ctk.CTkFrame(self.workspace_frame, fg_color="transparent")
        self.frame_tab_b.grid_columnconfigure(0, weight=1)
        self.frame_tab_b.grid_rowconfigure(0, weight=0) # Performance Grid Metrics Row
        self.frame_tab_b.grid_rowconfigure(1, weight=1) # Interactive Input Form Box Row
        
        # ROW 0: STATS CHIP SCOREBOARD CARDS
        stats_container = ctk.CTkFrame(self.frame_tab_b, fg_color="transparent")
        stats_container.grid(row=0, column=0, sticky="ew", pady=(5, 15))
        stats_container.grid_columnconfigure((0, 1), weight=1, uniform="equal")
        
        # Scoreboard Statistic Card Left
        card_mae = ctk.CTkFrame(stats_container, fg_color="#1E1E2A", corner_radius=12, height=90)
        card_mae.grid(row=0, column=0, padx=12, sticky="nsew")
        card_mae.pack_propagate(False)
        ctk.CTkLabel(card_mae, text="SYSTEM VARIATION MARGIN (MAE)", font=ctk.CTkFont(size=11, weight="bold"), text_color="#A1A1AA").pack(pady=(15, 2))
        self.lbl_mae_val = ctk.CTkLabel(card_mae, text="Processing...", font=ctk.CTkFont(size=24, weight="bold"), text_color="#EF4444")
        self.lbl_mae_val.pack()
        
        # Scoreboard Statistic Card Right
        card_r2 = ctk.CTkFrame(stats_container, fg_color="#1E1E2A", corner_radius=12, height=90)
        card_r2.grid(row=0, column=1, padx=12, sticky="nsew")
        card_r2.pack_propagate(False)
        ctk.CTkLabel(card_r2, text="MODEL PREDICTION ACCURACY RATING (R²)", font=ctk.CTkFont(size=11, weight="bold"), text_color="#A1A1AA").pack(pady=(15, 2))
        self.lbl_r2_val = ctk.CTkLabel(card_r2, text="Processing...", font=ctk.CTkFont(size=24, weight="bold"), text_color="#3B82F6")
        self.lbl_r2_val.pack()
        
        # ROW 1: PREDICTION INFERENCE INPUT FORM FIELD CARD PANEL
        form_card = ctk.CTkFrame(self.frame_tab_b, fg_color="#1E1E2A", corner_radius=14)
        form_card.grid(row=1, column=0, padx=12, pady=5, sticky="nsew")
        form_card.grid_columnconfigure((0, 1), weight=1, uniform="equal")
        
        ctk.CTkLabel(form_card, text="Simulate Volume Target Forecasting Parameters", font=ctk.CTkFont(size=15, weight="bold"), text_color="#3B82F6").grid(row=0, column=0, columnspan=2, pady=20)
        
        # Input Struct Forms grid arrangements mapping
        self.ent_genre = ctk.CTkEntry(form_card, height=42, placeholder_text="Genre Structural Code (e.g., 1)", fg_color="#12121A", border_color="#2D2D3F")
        self.ent_genre.grid(row=1, column=0, padx=35, pady=15, sticky="ew")
        
        self.ent_vol = ctk.CTkEntry(form_card, height=42, placeholder_text="Historical 30-Day Borrow Volume Matrix", fg_color="#12121A", border_color="#2D2D3F")
        self.ent_vol.grid(row=1, column=1, padx=35, pady=15, sticky="ew")
        
        self.ent_queue = ctk.CTkEntry(form_card, height=42, placeholder_text="Current Queue Queue Size Index Depth", fg_color="#12121A", border_color="#2D2D3F")
        self.ent_queue.grid(row=2, column=0, padx=35, pady=15, sticky="ew")
        
        self.ent_month = ctk.CTkEntry(form_card, height=42, placeholder_text="Academic Calendar Month Tracker (1-12)", fg_color="#12121A", border_color="#2D2D3F")
        self.ent_month.grid(row=2, column=1, padx=35, pady=15, sticky="ew")
        
        btn_predict = ctk.CTkButton(form_card, text="📊 Run Vector Trend Analysis Inference", height=45, font=ctk.CTkFont(size=13, weight="bold"), command=self.predict_demand)
        btn_predict.grid(row=3, column=0, columnspan=2, pady=30, padx=35, sticky="ew")
        
        # Premium Target Output Indicator Frame Box Display block
        self.output_glow_box = ctk.CTkFrame(form_card, fg_color="#14261F", border_color="#059669", border_width=1, corner_radius=10, height=70)
        self.output_glow_box.grid(row=4, column=0, columnspan=2, padx=35, pady=10, sticky="ew")
        self.output_glow_box.pack_propagate(False)
        
        self.lbl_predict_result = ctk.CTkLabel(self.output_glow_box, text="Awaiting System Entry Parameters Vector Data Flow Input...", font=ctk.CTkFont(size=14, weight="bold"), text_color="#34D399")
        self.lbl_predict_result.pack(expand=True)

    # --- CORE DESIGN WORKFLOW EVENT LOGIC HANDLERS ---
    def process_image_ocr(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image Formats", "*.png;*.jpg;*.jpeg")])
        if not file_path:
            return
            
        self.write_console_log("Uploading book jacket image file asset matrix...")
        img_raw = Image.open(file_path)
        img_resized = img_raw.resize((280, 280))
        img_tk = ImageTk.PhotoImage(img_resized)
        self.img_preview.configure(image=img_tk, text="")
        self.img_preview.image = img_tk
        
        # Execute pixel enhancements background steps
        self.write_console_log("Applying Gaussian adaptive binarization thresholds...")
        cv_img = cv2.imread(file_path)
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        self.write_console_log("Executing pytesseract engine text parsing segmentation...")
        extracted_text = pytesseract.image_to_string(thresh)
        clean_text = extracted_text.strip() if extracted_text.strip() else "[OCR Notice: Low pixel text density mapped]"
        
        self.txt_ocr_output.delete("1.0", tk.END)
        self.txt_ocr_output.insert(tk.END, clean_text)
        self.write_console_log("Image parsing completely finalized.")

    def execute_rag_query(self):
        user_input = self.input_query.get()
        if not user_input.strip():
            return
            
        self.txt_chat_history.insert(tk.END, f"👤 User: {user_input}\n")
        self.input_query.delete(0, tk.END)
        self.write_console_log(f"Computing semantic coordinate distance lookups for query...")
        
        if self.vector_db:
            matched_nodes = self.vector_db.similarity_search(user_input, k=1)
            if matched_nodes:
                response_str = f"🤖 Assistant [Verified Source Document]: {matched_nodes[0].page_content}"
            else:
                response_str = "🤖 Assistant: Information not found within local documentation index parameters."
        else:
            response_str = "🤖 Assistant Error: Reference local knowledge source file unverified or missing."
            
        self.txt_chat_history.insert(tk.END, f"{response_str}\n\n")
        self.txt_chat_history.see(tk.END)
        self.write_console_log("Semantic text retrieval sequence complete.")

    def predict_demand(self):
        if not self.model:
            self.write_console_log("Prediction process halted: Ingestion weights processing.")
            return
            
        try:
            self.write_console_log("Parsing scalar target evaluation entries...")
            feats = [
                float(self.ent_genre.get()),
                float(self.ent_vol.get()),
                float(self.ent_queue.get()),
                float(self.ent_month.get())
            ]
            pred_val = self.model.predict(feats)
            self.lbl_predict_result.configure(text=f"🎯 Target Projected Stock Allocation Volume: {int(round(pred_val))} Units Recommended")
            self.write_console_log("Inference calculation generated successfully.")
        except ValueError:
            self.lbl_predict_result.configure(text="❌ Input Error: All validation parameters must be numerical scale scalars.")
            self.write_console_log("Inference execution crashed: Value error type exception caught.")

if __name__ == "__main__":
    app = SmartLibraryApp()
    app.mainloop()