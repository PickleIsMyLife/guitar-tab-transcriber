import os
import threading
import traceback
from datetime import datetime

import customtkinter as ctk
from tkinter import filedialog, messagebox

try:
    import winsound
except ImportError:
    winsound = None  # не Windows — кнопка прослушивания будет отключена

import tab_engine

# ---------------------------------------------------------------------------
# Фирменная палитра — та же, что и в веб-версии (web/static/style.css),
# чтобы desktop и сайт выглядели как один продукт.
# ---------------------------------------------------------------------------
COLOR_BG = "#0a0b0f"
COLOR_CARD = "#15171f"
COLOR_CARD_ALT = "#191c26"
COLOR_BORDER = "#262a37"
COLOR_TEXT = "#eef0f4"
COLOR_MUTED = "#9aa2b4"

COLOR_ACCENT = "#7c5cff"
COLOR_ACCENT_HOVER = "#6a4ce0"
COLOR_ACCENT_2 = "#4f8cff"
COLOR_ACCENT_SOFT = "#211c38"

COLOR_SUCCESS = "#33d17a"
COLOR_SUCCESS_HOVER = "#28ad64"
COLOR_DANGER = "#ff5d6c"
COLOR_DANGER_HOVER = "#e14555"

COLOR_STEP_PENDING_BG = "#1c1f29"
COLOR_STEP_PENDING_TEXT = "#6b7280"

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(SCRIPT_DIR, "log.txt")

STEP_TITLES = ["Demucs", "Basic Pitch", "Ритм", "Готово"]


def log_error(context, exc):
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"\n=== {datetime.now().isoformat()} — {context} ===\n")
        f.write("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))


class GuitarTabApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("TabForge — AI Guitar Tab Transcriber")
        self.geometry("860x760")
        self.minsize(700, 600)
        self.configure(fg_color=COLOR_BG)

        self.selected_audio_path = None
        self.cancel_event = None
        self.last_result = None
        self.last_step = 0

        self._build_header()
        self._build_upload_card()
        self._build_progress_card()
        self._build_tab_card()
        self._build_save_card()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _card(self, parent, **kwargs):
        defaults = dict(fg_color=COLOR_CARD, corner_radius=16, border_width=1, border_color=COLOR_BORDER)
        defaults.update(kwargs)
        return ctk.CTkFrame(parent, **defaults)

    def _build_header(self):
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(padx=24, pady=(22, 10), fill="x")

        title_row = ctk.CTkFrame(header, fg_color="transparent")
        title_row.pack(anchor="w")

        ctk.CTkLabel(title_row, text="🎸", font=("Segoe UI Emoji", 22)).pack(side="left", padx=(0, 8))
        ctk.CTkLabel(
            title_row, text="Tab", text_color=COLOR_TEXT, font=("Segoe UI Semibold", 22)
        ).pack(side="left")
        ctk.CTkLabel(
            title_row, text="Forge", text_color=COLOR_ACCENT, font=("Segoe UI Semibold", 22)
        ).pack(side="left")

        ctk.CTkLabel(
            header,
            text="Аудио → гитарная табулатура с ритмом, паузами и тактами",
            text_color=COLOR_MUTED,
            font=("Segoe UI", 12),
        ).pack(anchor="w", pady=(2, 0))

    def _build_upload_card(self):
        card = self._card(self)
        card.pack(padx=24, pady=10, fill="x")
        card.grid_columnconfigure(1, weight=1)

        self.btn_select = ctk.CTkButton(
            card, text="📁 Выбрать MP3/WAV", command=self.select_file,
            fg_color=COLOR_ACCENT, hover_color=COLOR_ACCENT_HOVER,
            corner_radius=10, height=38, font=("Segoe UI Semibold", 13),
        )
        self.btn_select.grid(row=0, column=0, padx=16, pady=16, sticky="w")

        self.lbl_file = ctk.CTkLabel(
            card, text="Файл не выбран", text_color=COLOR_MUTED, font=("Segoe UI", 13), anchor="w"
        )
        self.lbl_file.grid(row=0, column=1, padx=(0, 16), pady=16, sticky="ew")

        action_row = ctk.CTkFrame(card, fg_color="transparent")
        action_row.grid(row=1, column=0, columnspan=2, padx=16, pady=(0, 16), sticky="ew")

        self.btn_start = ctk.CTkButton(
            action_row, text="⚡ Разбить на табы", command=self.start_processing_thread, state="disabled",
            fg_color=COLOR_ACCENT, hover_color=COLOR_ACCENT_HOVER,
            corner_radius=10, height=40, font=("Segoe UI Semibold", 13),
        )
        self.btn_start.pack(side="left", padx=(0, 10))

        self.btn_cancel = ctk.CTkButton(
            action_row, text="✖ Отменить", command=self.cancel_processing,
            state="disabled", fg_color="transparent", hover_color=COLOR_DANGER_HOVER,
            text_color=COLOR_DANGER, border_width=1, border_color=COLOR_DANGER,
            corner_radius=10, height=40, font=("Segoe UI", 13),
        )
        self.btn_cancel.pack(side="left")

    def _build_progress_card(self):
        card = self._card(self)
        card.pack(padx=24, pady=10, fill="x")

        # --- Степпер: 4 шага пайплайна, визуально как на сайте ---
        stepper_row = ctk.CTkFrame(card, fg_color="transparent")
        stepper_row.pack(padx=20, pady=(18, 6), fill="x")
        for i in range(4):
            stepper_row.grid_columnconfigure(i, weight=1)

        self.step_dots = []
        self.step_labels = []
        for i, title in enumerate(STEP_TITLES):
            col = ctk.CTkFrame(stepper_row, fg_color="transparent")
            col.grid(row=0, column=i, sticky="ew")

            dot = ctk.CTkLabel(
                col, text=str(i + 1), width=32, height=32, corner_radius=16,
                fg_color=COLOR_STEP_PENDING_BG, text_color=COLOR_STEP_PENDING_TEXT,
                font=("Segoe UI Semibold", 13),
            )
            dot.pack()

            lbl = ctk.CTkLabel(col, text=title, text_color=COLOR_STEP_PENDING_TEXT, font=("Segoe UI", 10))
            lbl.pack(pady=(4, 0))

            self.step_dots.append(dot)
            self.step_labels.append(lbl)

        self.progress = ctk.CTkProgressBar(
            card, mode="determinate", progress_color=COLOR_ACCENT, fg_color=COLOR_STEP_PENDING_BG, height=8
        )
        self.progress.set(0)
        self.progress.pack(padx=20, pady=(14, 8), fill="x")

        self.lbl_status = ctk.CTkLabel(
            card, text="Статус: Ожидание файла", text_color=COLOR_MUTED, font=("Segoe UI", 12)
        )
        self.lbl_status.pack(pady=(0, 16))

    def _build_tab_card(self):
        card = self._card(self, fg_color=COLOR_CARD_ALT)
        card.pack(padx=24, pady=10, fill="both", expand=True)

        ctk.CTkLabel(
            card, text="Табулатура", text_color=COLOR_TEXT, font=("Segoe UI Semibold", 13)
        ).pack(anchor="w", padx=18, pady=(14, 6))

        self.txt_tab = ctk.CTkTextbox(
            card, font=("Cascadia Code", 12), wrap="none",
            fg_color="#0a0b0f", text_color="#d7f5e3",
            corner_radius=10, border_width=1, border_color=COLOR_BORDER,
        )
        self.txt_tab.pack(padx=18, pady=(0, 18), fill="both", expand=True)

    def _build_save_card(self):
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(padx=24, pady=(4, 22), fill="x")

        self.btn_play = ctk.CTkButton(
            row, text="▶ Прослушать (синтез)", command=self.play_preview, state="disabled",
            fg_color=COLOR_ACCENT, hover_color=COLOR_ACCENT_HOVER,
            corner_radius=10, height=38, font=("Segoe UI Semibold", 13),
        )
        self.btn_play.pack(side="left", padx=(0, 10))
        if winsound is None:
            self.btn_play.configure(text="▶ Прослушивание недоступно")

        self.btn_save = ctk.CTkButton(
            row, text="💾 Сохранить как .txt", command=self.save_tab_txt, state="disabled",
            fg_color=COLOR_CARD, hover_color=COLOR_CARD_ALT, border_width=1, border_color=COLOR_BORDER,
            text_color=COLOR_TEXT, corner_radius=10, height=38, font=("Segoe UI", 13),
        )
        self.btn_save.pack(side="left", padx=(0, 10))

        self.btn_save_gp = ctk.CTkButton(
            row, text="🎸 Сохранить как Guitar Pro (.gp5)", command=self.save_tab_gp5, state="disabled",
            fg_color=COLOR_CARD, hover_color=COLOR_CARD_ALT, border_width=1, border_color=COLOR_BORDER,
            text_color=COLOR_TEXT, corner_radius=10, height=38, font=("Segoe UI", 13),
        )
        self.btn_save_gp.pack(side="left")
        if not tab_engine.guitarpro_available():
            self.btn_save_gp.configure(text="🎸 Guitar Pro недоступен (нет PyGuitarPro)")

    # ------------------------------------------------------------------
    # Степпер — обновление визуального состояния шагов
    # ------------------------------------------------------------------
    def _set_step_state(self, index, state):
        dot = self.step_dots[index]
        lbl = self.step_labels[index]
        if state == "done":
            dot.configure(fg_color=COLOR_SUCCESS, text_color="white", text="✓")
            lbl.configure(text_color=COLOR_SUCCESS)
        elif state == "active":
            dot.configure(fg_color=COLOR_ACCENT_SOFT, text_color=COLOR_ACCENT_2, text=str(index + 1))
            lbl.configure(text_color=COLOR_TEXT)
        elif state == "error":
            dot.configure(fg_color=COLOR_DANGER, text_color="white", text="!")
            lbl.configure(text_color=COLOR_DANGER)
        else:  # pending
            dot.configure(fg_color=COLOR_STEP_PENDING_BG, text_color=COLOR_STEP_PENDING_TEXT, text=str(index + 1))
            lbl.configure(text_color=COLOR_STEP_PENDING_TEXT)

    def _update_stepper(self, current_step, mode="active"):
        for i in range(4):
            n = i + 1
            if n < current_step or (n == current_step and mode == "done"):
                self._set_step_state(i, "done")
            elif n == current_step:
                self._set_step_state(i, mode)
            else:
                self._set_step_state(i, "pending")

    def _reset_stepper(self):
        for i in range(4):
            self._set_step_state(i, "pending")

    # ------------------------------------------------------------------
    # Логика обработки
    # ------------------------------------------------------------------
    def select_file(self):
        file_path = filedialog.askopenfilename(
            title="Выберите аудиофайл",
            filetypes=[("Audio Files", "*.mp3 *.wav *.flac *.m4a")]
        )
        if file_path:
            self.selected_audio_path = file_path
            self.lbl_file.configure(text=os.path.basename(file_path), text_color=COLOR_TEXT)
            self.btn_start.configure(state="normal")
            self.lbl_status.configure(text="Статус: Готов к обработке")

    def start_processing_thread(self):
        self.btn_start.configure(state="disabled")
        self.btn_select.configure(state="disabled")
        self.btn_save.configure(state="disabled")
        self.btn_save_gp.configure(state="disabled")
        self.btn_play.configure(state="disabled")
        self.btn_cancel.configure(state="normal")
        self.progress.set(0)
        self.last_result = None
        self.last_step = 0
        self._reset_stepper()

        self.cancel_event = threading.Event()

        thread = threading.Thread(target=self.process_audio)
        thread.daemon = True
        thread.start()

    def cancel_processing(self):
        if self.cancel_event is not None:
            self.cancel_event.set()
            self.lbl_status.configure(text="Статус: Отмена...")
            self.btn_cancel.configure(state="disabled")

    def on_progress(self, step, total_steps, message):
        # Вызывается из фонового потока — обновляем UI через after(), чтобы не трогать
        # виджеты Tkinter напрямую из чужого потока.
        self.after(0, self._apply_progress, step, total_steps, message)

    def _apply_progress(self, step, total_steps, message):
        self.progress.set(step / total_steps)
        self.lbl_status.configure(text=f"Статус: {message}")
        self.last_step = step
        self._update_stepper(step, mode="active")

    def process_audio(self):
        try:
            work_dir = SCRIPT_DIR
            result = tab_engine.run_pipeline(
                self.selected_audio_path,
                work_dir,
                progress_cb=self.on_progress,
                cancel_event=self.cancel_event,
            )
            self.after(0, self._on_success, result)

        except tab_engine.PipelineError as e:
            self.after(0, self._on_error, "Ошибка обработки", str(e), None)
        except Exception as e:
            log_error("Необработанная ошибка в process_audio", e)
            self.after(0, self._on_error, "Непредвиденная ошибка", str(e), e)

    def _on_success(self, result):
        self.last_result = result
        self.txt_tab.delete("1.0", "end")
        self.txt_tab.insert("1.0", result["tab_text"])

        self.lbl_status.configure(text="Статус: Готово! 🎉")
        self.progress.set(1.0)
        self._update_stepper(4, mode="done")
        self.btn_save.configure(state="normal")
        if result.get("gp5_available"):
            self.btn_save_gp.configure(state="normal")
        if winsound is not None and result.get("preview_wav_path"):
            self.btn_play.configure(state="normal")

        self.btn_start.configure(state="normal")
        self.btn_select.configure(state="normal")
        self.btn_cancel.configure(state="disabled")

    def _on_error(self, title, message, exc):
        self.lbl_status.configure(text=f"Статус: {title}")
        self._update_stepper(max(self.last_step, 1), mode="error")
        detail = message
        if exc is not None:
            detail += f"\n\nПодробности сохранены в {LOG_PATH}"
        messagebox.showerror(title, detail)

        self.btn_start.configure(state="normal")
        self.btn_select.configure(state="normal")
        self.btn_cancel.configure(state="disabled")

    def play_preview(self):
        if winsound is None or not self.last_result or not self.last_result.get("preview_wav_path"):
            return
        try:
            winsound.PlaySound(self.last_result["preview_wav_path"], winsound.SND_FILENAME | winsound.SND_ASYNC)
        except Exception as e:
            log_error("Ошибка проигрывания превью", e)
            messagebox.showerror("Ошибка", f"Не удалось проиграть превью: {e}")

    def save_tab_txt(self):
        tab_content = self.txt_tab.get("1.0", "end-ascii")
        if not tab_content.strip():
            return

        save_path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text File", "*.txt")]
        )
        if save_path:
            with open(save_path, "w", encoding="utf-8") as f:
                f.write(tab_content)
            messagebox.showinfo("Успех", f"Табулатура сохранена в:\n{save_path}")

    def save_tab_gp5(self):
        if not self.last_result or not self.last_result.get("grid"):
            messagebox.showwarning("Нет данных", "Сначала обработайте аудиофайл.")
            return

        save_path = filedialog.asksaveasfilename(
            defaultextension=".gp5",
            filetypes=[("Guitar Pro 5", "*.gp5")]
        )
        if not save_path:
            return

        try:
            tab_engine.render_guitarpro(self.last_result["grid"], self.last_result["bpm"], save_path)
            messagebox.showinfo("Успех", f"Guitar Pro файл сохранён в:\n{save_path}")
        except tab_engine.PipelineError as e:
            messagebox.showerror("Ошибка экспорта", str(e))
        except Exception as e:
            log_error("Ошибка экспорта в Guitar Pro", e)
            messagebox.showerror("Ошибка экспорта", f"{e}\n\nПодробности сохранены в {LOG_PATH}")


if __name__ == "__main__":
    app = GuitarTabApp()
    app.mainloop()
