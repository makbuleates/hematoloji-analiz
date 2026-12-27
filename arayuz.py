"""
Hematoloji Analiz Sistemi
Konya Teknik Üniversitesi – Makbule Ateş
YOLOv8 + BCCD Dataset (veriseti/train  &  veriseti/test)
"""

import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import os
from datetime import datetime
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import threading

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

# ─────────────────────────────────────────────────────────────────────────────
#  Renk Paleti  (Obsidian + Cyan tıbbi teması)
# ─────────────────────────────────────────────────────────────────────────────
C = {
    "bg":        "#0d1117",
    "panel":     "#161b22",
    "border":    "#21262d",
    "accent":    "#00b4d8",
    "accent2":   "#0077b6",
    "green":     "#3fb950",
    "red":       "#f85149",
    "yellow":    "#e3b341",
    "purple":    "#bc8cff",
    "txt":       "#e6edf3",
    "txt_dim":   "#8b949e",
    "card_rbc":  "#1c1214",
    "card_wbc":  "#111521",
    "card_plt":  "#141120",
}

FONT_TITLE = ("Segoe UI", 13, "bold")
FONT_BODY  = ("Segoe UI", 10)
FONT_SMALL = ("Segoe UI", 9)
FONT_NUM   = ("Segoe UI", 28, "bold")
FONT_MONO  = ("Consolas", 9)

IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')


# ─────────────────────────────────────────────────────────────────────────────
class BloodAnalyzer:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Hematoloji Analiz Sistemi")
        self.root.configure(bg=C["bg"])
        self.root.geometry("1440x860")
        self.root.minsize(1100, 700)

        self.base_dir   = os.path.dirname(os.path.abspath(__file__))
        self.model_path = os.path.join(self.base_dir, "best.pt")

        self.model            = None
        self.model_error      = None   # model yüklenemezse nedeni
        self.current_mode     = "MANUEL"
        self.image_list       = []
        self.current_img_path = None
        self._tk_img          = None
        self._timer_running   = False

        self._show_splash()

    # ══════════════════════════════════════════════════════════════════════
    #  EKRAN 0 – Açılış Ekranı
    # ══════════════════════════════════════════════════════════════════════
    def _show_splash(self):
        self._destroy_children()
        self._timer_running = False

        splash = tk.Frame(self.root, bg=C["bg"])
        splash.place(relx=0, rely=0, relwidth=1, relheight=1)
        self._splash = splash

        tk.Frame(splash, bg=C["accent"], height=3).pack(fill="x")

        center = tk.Frame(splash, bg=C["bg"])
        center.place(relx=0.5, rely=0.45, anchor="center")

        tk.Label(center, text="🔬", font=("Segoe UI Emoji", 64),
                 bg=C["bg"], fg=C["accent"]).pack()

        tk.Label(center,
                 text="HEMATOLOJİ ANALİZ SİSTEMİ",
                 font=("Segoe UI", 28, "bold"),
                 bg=C["bg"], fg=C["txt"]).pack(pady=(10, 6))

        tk.Label(center,
                 text="Derin Öğrenme ile Mikroskobik Kan Hücresi Tespiti",
                 font=("Segoe UI", 12),
                 bg=C["bg"], fg=C["txt_dim"]).pack()

        tk.Label(center,
                 text="YOLOv8 · BCCD Dataset · Konya Teknik Üniversitesi",
                 font=("Segoe UI", 10),
                 bg=C["bg"], fg=C["txt_dim"]).pack(pady=(4, 50))

        tk.Button(center,
                  text="  ▶   BAŞLA  ",
                  font=("Segoe UI", 16, "bold"),
                  bg=C["accent"], fg="white",
                  relief="flat", bd=0,
                  padx=40, pady=14,
                  cursor="hand2",
                  command=lambda: self._start("MANUEL")).pack()

        tk.Label(splash,
                 text="Makbule Ateş · mAP@0.5: %90.4 (72 test görüntüsü)  ·  YOLOv8s  ·  50 Epoch  ·  640×640",
                 font=FONT_SMALL, bg=C["bg"], fg=C["txt_dim"]).place(
                     relx=0.5, rely=0.92, anchor="center")

    # ══════════════════════════════════════════════════════════════════════
    #  Mod Başlatma
    # ══════════════════════════════════════════════════════════════════════
    def _start(self, mode: str):
        self.current_mode     = mode
        self.current_img_path = None
        self._scan_images()
        self._splash.destroy()
        self._build_main()
        self._timer_running = True
        self._tick()
        threading.Thread(target=self._load_model_then_analyze, daemon=True).start()

    def _load_model_then_analyze(self):
        self._load_model()

    def _scan_images(self):
        folder = os.path.join(self.base_dir, "veriseti")
        self.image_list = []
        if os.path.isdir(folder):
            for root_dir, _, files in os.walk(folder):
                for f in files:
                    if f.lower().endswith(IMG_EXTS):
                        self.image_list.append(os.path.join(root_dir, f))

    def _load_model(self):
        self.model_error = None
        if not YOLO_AVAILABLE:
            self.model_error = ("ultralytics kurulu değil.\n\n"
                                "Kurmak için: pip install ultralytics")
        elif not os.path.exists(self.model_path):
            self.model_error = ("Model dosyası bulunamadı.\n\n"
                                f"best.pt dosyasını şu klasöre koyun:\n{self.base_dir}")
        else:
            try:
                self.model = YOLO(self.model_path)
                self._set_status(f"Model yüklendi ✓  ({os.path.basename(self.model_path)})")
                return
            except Exception as e:
                self.model_error = f"Model yüklenemedi:\n{e}"
        self._set_status("⚠ Model yüklenemedi, analiz yapılamaz", warn=True)

    # ══════════════════════════════════════════════════════════════════════
    #  ANA ARAYÜZ MİMARİSİ
    # ══════════════════════════════════════════════════════════════════════
    def _build_main(self):
        self._destroy_children()

        # ── Üst bar ──────────────────────────────────────────────────────
        bar = tk.Frame(self.root, bg=C["panel"], height=52)
        bar.pack(fill="x")
        bar.pack_propagate(False)

        tk.Frame(bar, bg=C["accent"], width=4).pack(side="left", fill="y")

        tk.Label(bar, text="🔬  Hematoloji Analiz Sistemi",
                 font=("Segoe UI", 13, "bold"),
                 bg=C["panel"], fg=C["txt"]).pack(side="left", padx=16, pady=14)

        self._mode_badge = tk.Label(bar, text=f"  {self.current_mode} ANALİZ  ",
                                    font=("Segoe UI", 10, "bold"),
                                    bg=C["accent"], fg="white")
        self._mode_badge.pack(side="left", padx=4)

        tk.Button(bar, text="⟵ Geri",
                  font=FONT_SMALL, bg=C["border"], fg=C["txt"],
                  relief="flat", padx=10, pady=4, cursor="hand2",
                  command=self._go_back).pack(side="right", padx=14)

        self._clock_lbl = tk.Label(bar, font=FONT_SMALL,
                                    bg=C["panel"], fg=C["txt_dim"])
        self._clock_lbl.pack(side="right", padx=20)

        # ── İçerik ───────────────────────────────────────────────────────
        body = tk.Frame(self.root, bg=C["bg"])
        body.pack(fill="both", expand=True, padx=12, pady=10)

        self._build_left(body)
        self._build_right(body)
        self._build_center(body)

        # ── Alt durum çubuğu ─────────────────────────────────────────────
        foot = tk.Frame(self.root, bg=C["panel"], height=28)
        foot.pack(fill="x", side="bottom")
        foot.pack_propagate(False)
        tk.Frame(foot, bg=C["accent"], width=4).pack(side="left", fill="y")
        self._status_var = tk.StringVar(value="Hazır — görüntü seçin")
        tk.Label(foot, textvariable=self._status_var,
                 font=FONT_SMALL, bg=C["panel"], fg=C["txt_dim"],
                 anchor="w").pack(side="left", padx=10)

    # ── SOL PANEL (Görüntü ve Butonlar) ──────────────────────────────────
    def _build_left(self, parent):
        left = tk.Frame(parent, bg=C["panel"])
        left.pack(side="left", fill="both", padx=(0, 8))

        tk.Label(left, text="GÖRÜNTÜ",
                 font=("Segoe UI", 9, "bold"),
                 bg=C["panel"], fg=C["txt_dim"]).pack(anchor="w", padx=16, pady=(12, 4))

        self.img_canvas = tk.Canvas(left, bg="#090d13",
                                    width=540, height=420,
                                    highlightthickness=1,
                                    highlightbackground=C["border"])
        self.img_canvas.pack(padx=12)

        self._fname_var = tk.StringVar(value="— görüntü seçilmedi —")
        tk.Label(left, textvariable=self._fname_var,
                 font=FONT_MONO, bg=C["panel"], fg=C["txt_dim"]).pack(pady=6)

        btn_row = tk.Frame(left, bg=C["panel"])
        btn_row.pack(pady=8)

        self._btn_random  = self._make_btn(btn_row, "📂  Görüntü Seç", C["accent2"], self.load_from_folder)
        self._btn_analyze = self._make_btn(btn_row, "🔬  Analiz Et", C["green"],   self.analyze, state="disabled")
        self._btn_save    = self._make_btn(btn_row, "💾  Kaydet",    C["yellow"],  self.save_report, fg="black", state="disabled")

        self._btn_random.pack(side="left", padx=6)
        self._btn_analyze.pack(side="left", padx=6)
        self._btn_save.pack(side="left", padx=6)

    # ── ORTA PANEL (Metrikler ve Grafik) ──────────────────────────────────
    def _build_center(self, parent):
        mid = tk.Frame(parent, bg=C["bg"])
        mid.pack(side="left", fill="both", expand=True, padx=(0, 8))

        tk.Label(mid, text="ANALİZ SONUÇLARI",
                 font=("Segoe UI", 9, "bold"),
                 bg=C["bg"], fg=C["txt_dim"]).pack(anchor="w", pady=(12, 6))

        cards_row = tk.Frame(mid, bg=C["bg"])
        cards_row.pack(fill="x")

        self._rbc_lbl, _ = self._metric_card(
            cards_row, "RBC", "Eritrosit", C["red"], C["card_rbc"])
        self._wbc_lbl, _ = self._metric_card(
            cards_row, "WBC", "Lökosit", C["accent"], C["card_wbc"])
        self._plt_lbl, _ = self._metric_card(
            cards_row, "PLT", "Trombosit", C["purple"], C["card_plt"])

        conf_card = tk.Frame(mid, bg=C["panel"])
        conf_card.pack(fill="x", pady=(8, 0))
        tk.Label(conf_card, text="🎯  Ort. Güven Skoru",
                 font=FONT_BODY, bg=C["panel"], fg=C["txt_dim"]).pack(side="left", padx=16, pady=10)
        self._conf_lbl = tk.Label(conf_card, text="—",
                                   font=("Segoe UI", 16, "bold"),
                                   bg=C["panel"], fg=C["yellow"])
        self._conf_lbl.pack(side="right", padx=16)

        fig_frame = tk.Frame(mid, bg=C["panel"])
        fig_frame.pack(fill="both", expand=True, pady=(8, 0))

        self.fig = plt.Figure(figsize=(5, 3.2), dpi=96)
        self.fig.patch.set_facecolor(C["panel"])
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor(C["bg"])

        self.canvas_plot = FigureCanvasTkAgg(self.fig, fig_frame)
        self.canvas_plot.get_tk_widget().configure(bg=C["panel"], highlightthickness=0)
        self.canvas_plot.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)
        self._draw_empty_chart()

    # ── SAĞ PANEL (Laboratuvar Raporu Metni) ─────────────────────────────
    def _build_right(self, parent):
        right = tk.Frame(parent, bg=C["panel"], width=360)
        right.pack(side="right", fill="both")
        right.pack_propagate(False)

        tk.Label(right, text="LABORATUVAR RAPORU",
                 font=("Segoe UI", 9, "bold"),
                 bg=C["panel"], fg=C["txt_dim"]).pack(anchor="w", padx=16, pady=(12, 4))

        txt_frame = tk.Frame(right, bg=C["panel"])
        txt_frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        self.report_txt = tk.Text(txt_frame, wrap="word", font=FONT_MONO,
                                   bg=C["bg"], fg=C["txt"],
                                   insertbackground=C["accent"],
                                   selectbackground=C["accent2"],
                                   relief="flat", bd=0, padx=10, pady=8)
        sb = tk.Scrollbar(txt_frame, bg=C["panel"],
                          troughcolor=C["bg"], command=self.report_txt.yview)
        self.report_txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.report_txt.pack(side="left", fill="both", expand=True)

        self.report_txt.insert("1.0",
            "\n  Analiz bekleniyor…\n\n"
            "  1. Görüntü Seç butonuna tıklayın\n"
            "  2. Analiz Et butonuna tıklayın\n"
            "  3. Sonuçlar burada görünecek")
        self.report_txt.configure(state="disabled")

    # ══════════════════════════════════════════════════════════════════════
    #  GÖRÜNTÜ SEÇİMİ VE DETEKSIYON ÇİZİMLERİ
    # ══════════════════════════════════════════════════════════════════════
    def load_from_folder(self):
        init_dir = os.path.join(self.base_dir, "veriseti")
        if not os.path.isdir(init_dir):
            init_dir = self.base_dir

        path = filedialog.askopenfilename(
            title="Görüntü Seç (Train veya Test Klasörünü Seçebilirsiniz)",
            initialdir=init_dir,
            filetypes=[
                ("Görüntü Dosyaları", "*.jpg *.jpeg *.png *.bmp"),
                ("Tüm Dosyalar", "*.*")
            ]
        )
        if not path:
            return

        self.current_img_path = path
        self._fname_var.set(os.path.basename(path))
        
        path_normalized = path.replace("\\", "/")
        if "veriseti/test" in path_normalized:
            self.current_mode = "TEST"
            self._mode_badge.configure(text="  TEST ANALİZ  ", bg=C["accent"])
        elif "veriseti/train" in path_normalized:
            self.current_mode = "TRAIN"
            self._mode_badge.configure(text="  TRAIN ANALİZ  ", bg=C["green"])
        else:
            self.current_mode = "MANUEL"
            self._mode_badge.configure(text="  MANUEL ANALİZ  ", bg=C["purple"])

        if not self._show_image(path):
            self.current_img_path = None
            self._btn_analyze.configure(state="disabled")
            self._set_status(f"⚠ {os.path.basename(path)} açılamadı", warn=True)
            messagebox.showerror("Hata", "Görüntü açılamadı. Dosya bozuk olabilir.")
            return
        self._btn_analyze.configure(state="normal")
        self._btn_save.configure(state="disabled")   # eski görüntünün raporu kaydedilmesin
        self._set_status(f"[{self.current_mode}]  {os.path.basename(path)} yüklendi")

    @staticmethod
    def _read_image(path):
        """cv2.imread, Windows'ta Türkçe karakterli yolları açamaz; bu yöntem açar."""
        try:
            return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        except (OSError, cv2.error):
            return None

    def _show_image(self, src, detections=None):
        if isinstance(src, str):
            bgr = self._read_image(src)
            if bgr is None:
                return False
            img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            img = src.copy()

        if detections:
            COLS = {"RBC": (240, 80, 80), "WBC": (80, 140, 240), "Platelets": (180, 100, 220)}
            for d in detections:
                x1, y1, x2, y2 = d["box"]
                col = COLS.get(d["class"], (200, 200, 200))
                
                cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
                
                lbl = f"{d['class']} {d['conf']:.2f}"
                (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                
                cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), col, -1)
                cv2.putText(img, lbl, (x1 + 2, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

        pil = Image.fromarray(img)
        pil.thumbnail((530, 410))
        self._tk_img = ImageTk.PhotoImage(pil)
        self.img_canvas.delete("all")
        self.img_canvas.create_image(270, 210, image=self._tk_img, anchor="center")
        return True

    # ══════════════════════════════════════════════════════════════════════
    #  YOLO INFERENCE
    # ══════════════════════════════════════════════════════════════════════
    def analyze(self):
        if not self.current_img_path:
            messagebox.showerror("Hata", "Önce bir görüntü yükleyin.")
            return
        if self.model is None:
            if self.model_error:
                messagebox.showerror("Model yok", self.model_error)
            else:
                messagebox.showinfo("Bekleyin", "Model hâlâ yükleniyor, birkaç saniye sonra tekrar deneyin.")
            return
        self._set_status("🔬 Analiz yapılıyor…")
        self._btn_analyze.configure(state="disabled")
        threading.Thread(target=self._yolo_inference, daemon=True).start()

    def _yolo_inference(self):
        try:
            results = self.model.predict(self._read_image(self.current_img_path), conf=0.30, iou=0.45, verbose=False)
            r = results[0]
            counts = {"RBC": 0, "WBC": 0, "Platelets": 0}
            dets, confs = [], []
            
            for box in r.boxes:
                cname = r.names[int(box.cls[0])]
                conf  = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                dets.append({"box": (x1, y1, x2, y2), "class": cname, "conf": conf})
                if cname in counts:
                    counts[cname] += 1
                confs.append(conf)
                
            avg = float(np.mean(confs)) if confs else 0.0
            self.root.after(0, lambda: self._finish(counts["RBC"], counts["WBC"], counts["Platelets"], avg, dets))
            
        except Exception as e:
            self.root.after(0, lambda msg=str(e): self._analysis_failed(msg))

    def _analysis_failed(self, msg):
        self._btn_analyze.configure(state="normal")
        self._set_status("⚠ Analiz yapılamadı", warn=True)
        messagebox.showerror("Analiz hatası", msg)

    def _finish(self, rbc, wbc, plt_c, avg_conf, dets):
        self._show_image(self.current_img_path, detections=dets)
        self._update_metrics(rbc, wbc, plt_c, avg_conf)
        self._update_chart(rbc, wbc, plt_c)
        self._write_report(rbc, wbc, plt_c, avg_conf, len(dets))
        self._btn_analyze.configure(state="normal")
        self._btn_save.configure(state="normal")
        self._set_status(
            f"✅  [{self.current_mode}]  Analiz tamamlandı  —  "
            f"RBC: {rbc}  WBC: {wbc}  PLT: {plt_c}  "
            f"Güven: %{avg_conf * 100:.1f}")

    # ══════════════════════════════════════════════════════════════════════
    #  METRİK / GRAFİK GÜNCELLEMELERİ 
    # ══════════════════════════════════════════════════════════════════════
    def _update_metrics(self, rbc, wbc, plt_c, avg_conf):
        self._rbc_lbl.configure(text=str(rbc),   fg=C["red"])
        self._wbc_lbl.configure(text=str(wbc),   fg=C["accent"])
        self._plt_lbl.configure(text=str(plt_c), fg=C["purple"])
        self._conf_lbl.configure(text=f"%{avg_conf * 100:.1f}")

    def _update_chart(self, rbc, wbc, plt_c):
        self.ax.clear()
        self.ax.set_facecolor(C["bg"])

        cats   = ["RBC", "WBC", "PLT"]
        vals   = [rbc, wbc, plt_c]
        colors = [C["red"], C["accent"], C["purple"]]
        x      = np.arange(3)
        w      = 0.5

        max_val = max(vals) if max(vals) > 0 else 1
        vis_vals = [v if v > 0 else max_val * 0.04 for v in vals]
        alphas   = [1.0 if v > 0 else 0.3 for v in vals]

        for i in range(3):
            self.ax.bar(x[i], vis_vals[i], w,
                        color=colors[i], alpha=alphas[i],
                        zorder=3, edgecolor=C["border"], linewidth=0.6)

        self.ax.set_xticks(x)
        self.ax.set_xticklabels(cats, color=C["txt"], fontsize=10, fontweight="bold")
        self.ax.tick_params(colors=C["txt_dim"], length=0)
        self.ax.set_ylabel("Tespit Edilen Hücre Sayısı", color=C["txt_dim"], fontsize=8)
        self.ax.set_title(f"Hücre Sayısı Dağılımı  [{self.current_mode}]",
                          color=C["txt"], fontsize=9, pad=8)
        self.ax.set_ylim(0, max_val * 1.45)
        self.ax.spines[:].set_color(C["border"])
        self.ax.grid(axis="y", color=C["border"], linewidth=0.5, zorder=0)

        for i, val in enumerate(vals):
            self.ax.text(x[i], vis_vals[i] + max_val * 0.06,
                         str(val),
                         ha="center", va="bottom",
                         color=colors[i], fontsize=13, fontweight="bold")

        self.canvas_plot.draw()

    def _draw_empty_chart(self):
        self.ax.set_facecolor(C["bg"])
        self.ax.set_title("Analiz bekleniyor…", color=C["txt_dim"], fontsize=9)
        self.ax.tick_params(colors=C["txt_dim"])
        self.ax.spines[:].set_color(C["border"])
        self.canvas_plot.draw()

    # ══════════════════════════════════════════════════════════════════════
    #  RAPORLAMA SİSTEMİ
    # ══════════════════════════════════════════════════════════════════════
    def _write_report(self, rbc, wbc, plt_c, avg, total):
        fname = self._fname_var.get()
        body = (
            f"{'─' * 38}\n"
            f"  HEMATOLOJİ LABORATUVARI RAPORU\n"
            f"{'─' * 38}\n\n"
            f"  Tarih    : {datetime.now():%d.%m.%Y  %H:%M:%S}\n"
            f"  Mod      : {self.current_mode}\n"
            f"  Dosya    : {fname}\n"
            f"  Model    : YOLOv8s\n\n"
            f"{'─' * 38}\n"
            f"  TESPİT SONUÇLARI\n"
            f"{'─' * 38}\n\n"
            f"  🔴 RBC (Eritrosit)   : {rbc:>4} adet\n"
            f"  ⚪ WBC (Lökosit)     : {wbc:>4} adet\n"
            f"  🟣 PLT (Trombosit)   : {plt_c:>4} adet\n\n"
            f"  Toplam Hücre         : {total:>4} adet\n"
            f"  Ort. Güven Skoru     : %{avg * 100:.1f}\n\n"
            f"{'─' * 38}\n"
        )
        self.report_txt.configure(state="normal")
        self.report_txt.delete("1.0", "end")
        self.report_txt.insert("1.0", body)
        self.report_txt.configure(state="disabled")

    def save_report(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Metin", "*.txt")],
            initialfile=f"Rapor_{self.current_mode}_{datetime.now():%Y%m%d_%H%M%S}.txt")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.report_txt.get("1.0", "end"))
            messagebox.showinfo("Kaydedildi", f"Rapor kaydedildi:\n{path}")

    def _make_btn(self, parent, text, bg, cmd, fg="white", state="normal"):
        return tk.Button(parent, text=text,
                         font=("Segoe UI", 10, "bold"),
                         bg=bg, fg=fg, relief="flat", bd=0,
                         padx=14, pady=7, cursor="hand2",
                         state=state, command=cmd,
                         activebackground=bg, activeforeground=fg)

    def _metric_card(self, parent, code, name, accent, bg):
        card = tk.Frame(parent, bg=bg)
        card.pack(side="left", fill="both", expand=True, padx=4)
        tk.Frame(card, bg=accent, height=3).pack(fill="x")
        tk.Label(card, text=code, font=("Segoe UI", 10, "bold"),
                 bg=bg, fg=accent).pack(pady=(10, 0))
        tk.Label(card, text=name, font=FONT_SMALL,
                 bg=bg, fg=C["txt_dim"]).pack()
        lbl = tk.Label(card, text="—", font=FONT_NUM, bg=bg, fg=C["txt"])
        lbl.pack(pady=(4, 0))
        tk.Label(card, text="görüntüdeki adet", font=FONT_SMALL,
                 bg=bg, fg=C["txt_dim"]).pack(pady=(0, 10))
        return lbl, card

    def _tick(self):
        if not self._timer_running:
            return
        try:
            self._clock_lbl.configure(
                text=datetime.now().strftime("%d.%m.%Y  %H:%M:%S"))
            self.root.after(1000, self._tick)
        except tk.TclError:
            pass

    def _set_status(self, msg, warn=False):
        def _do():
            try:
                self._status_var.set(msg)
            except (tk.TclError, AttributeError):
                pass
        self.root.after(0, _do)

    def _go_back(self):
        self._timer_running = False
        self._destroy_children()
        self.model            = None
        self.current_mode     = "MANUEL"
        self.current_img_path = []
        self._show_splash()

    def _destroy_children(self):
        for w in self.root.winfo_children():
            w.destroy()


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    app  = BloodAnalyzer(root)
    root.mainloop()