import os
import sys
import threading
import subprocess
import shutil
import tempfile
import mido
import torch
import torch.nn as nn
import torchaudio
import customtkinter as ctk
from tkinter import filedialog, messagebox

# Попытка импорта библиотеки для интеграции GuitarSet с Hugging Face
try:
    from datasets import load_dataset
    HF_DATASETS_AVAILABLE = True
except ImportError:
    HF_DATASETS_AVAILABLE = False

# Настройки внешнего вида CustomTkinter
ctk.set_appearance_mode("System")  # Dark / Light / System
ctk.set_default_color_theme("blue")

# Ноты стандартного строя гитары (E2, A2, D3, G3, B3, E4)
STRING_PITCHES = [64, 59, 55, 50, 45, 40]  # e, B, G, D, A, E
STRING_NAMES = ["e", "B", "G", "D", "A", "E"]

TARGET_SR = 16000
WINDOW_SEC = 0.2
N_STRINGS = 6
N_FRETS = 22
MODEL_FILENAME = "string_fret_model.pth"

mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=TARGET_SR, n_fft=1024, hop_length=256, n_mels=64
)


class StringFretNet(nn.Module):
    """Архитектура модели для предсказания струны и лада."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((8, 8)),
        )
        self.fc = nn.Linear(32 * 8 * 8, 128)
        self.relu = nn.ReLU()
        self.string_head = nn.Linear(128, N_STRINGS)
        self.fret_head = nn.Linear(128, N_FRETS)

    def forward(self, x):
        x = self.conv(x)
        x = torch.flatten(x, 1)
        x = self.relu(self.fc(x))
        return self.string_head(x), self.fret_head(x)


def get_candidate_positions(note):
    """Возвращает все возможные (струна, лад) для данной MIDI-ноты."""
    candidates = []
    for string_idx, base_pitch in enumerate(STRING_PITCHES):
        fret = note - base_pitch
        if 0 <= fret <= 21:
            candidates.append((string_idx, fret))
    return candidates


def choose_best_position(note, last_fret):
    """Эвристический выбор позиции (запасной вариант)."""
    candidates = get_candidate_positions(note)
    if not candidates:
        return None, None

    def score(candidate):
        string_idx, fret = candidate
        fret_distance = abs(fret - last_fret) if last_fret is not None else 0
        comfort_penalty = fret * 0.05
        return fret_distance + comfort_penalty

    string_idx, fret = min(candidates, key=score)
    return string_idx, fret


def get_note_events_with_time(mid):
    """Сводит все треки MIDI в единый список (время_в_секундах, note)."""
    ticks_per_beat = mid.ticks_per_beat
    tempo = 500000  # 120 BPM по умолчанию
    abs_time = 0.0
    events = []

    for msg in mido.merge_tracks(mid.tracks):
        abs_time += mido.tick2second(msg.time, ticks_per_beat, tempo)
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            events.append((abs_time, msg.note))

    return events


def predict_position_with_model(model, device, audio_tensor, onset_sec):
    """Прогоняет аудиоокно ноты через модель для предсказания струны и лада."""
    if model is None or audio_tensor is None:
        return None, None

    window_len = int(WINDOW_SEC * TARGET_SR)
    onset_sample = int(onset_sec * TARGET_SR)
    end_sample = onset_sample + window_len
    if onset_sample < 0 or end_sample > audio_tensor.shape[0]:
        return None, None

    snippet = audio_tensor[onset_sample:end_sample].unsqueeze(0)
    spec = mel_transform(snippet)
    spec = torch.log(spec + 1e-6).unsqueeze(0).to(device)

    with torch.no_grad():
        string_logits, fret_logits = model(spec)

    dataset_string_idx = int(string_logits.argmax(dim=1).item())
    fret = int(fret_logits.argmax(dim=1).item())

    # Инверсия индексов струн под нумерацию приложения
    string_idx = (N_STRINGS - 1) - dataset_string_idx

    if not (0 <= fret <= 21):
        return None, None

    return string_idx, fret


def midi_to_tab_text(midi_path, audio_tensor=None, model=None, device="cpu"):
    """Формирует текстовую табулатуру из MIDI файла."""
    mid = mido.MidiFile(midi_path)
    events = get_note_events_with_time(mid)

    strings = [[] for _ in range(6)]
    last_fret = None

    for onset_sec, note in events:
        string_idx, fret = predict_position_with_model(model, device, audio_tensor, onset_sec)

        if string_idx is None:
            string_idx, fret = choose_best_position(note, last_fret)

        if string_idx is not None:
            for i in range(6):
                strings[i].append(f"-{fret}-" if i == string_idx else "---")
            last_fret = fret

    tab_lines = []
    for i in range(6):
        line = f"{STRING_NAMES[i]}|" + "".join(strings[i]) + "|"
        tab_lines.append(line)

    return "\n".join(tab_lines)


class GuitarTabApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("AI Guitar Tab Transcriber (+ GuitarSet Integration)")
        self.geometry("850x700")
        self.resizable(True, True)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.trained_model = self.try_load_model()
        self.selected_audio_path = None

        # --- Секция выбора файла ---
        self.file_frame = ctk.CTkFrame(self)
        self.file_frame.pack(padx=20, pady=15, fill="x")

        self.btn_select = ctk.CTkButton(self.file_frame, text="📁 Выбрать MP3/WAV", command=self.select_file)
        self.btn_select.pack(side="left", padx=10, pady=10)

        # Кнопка подгрузки семпла напрямую из GuitarSet
        self.btn_guitarset = ctk.CTkButton(
            self.file_frame, 
            text="🤗 Загрузить из GuitarSet", 
            fg_color="#6366F1", 
            hover_color="#4F46E5",
            command=self.start_guitarset_download_thread
        )
        self.btn_guitarset.pack(side="left", padx=10, pady=10)

        self.lbl_file = ctk.CTkLabel(self.file_frame, text="Файл не выбран", text_color="gray")
        self.lbl_file.pack(side="left", padx=10, pady=10)

        # --- Кнопка старта и статус ---
        self.btn_start = ctk.CTkButton(self, text="⚡ Разбить на табы", command=self.start_processing_thread, state="disabled")
        self.btn_start.pack(padx=20, pady=5)

        model_status = "модель GuitarSet загружена ✅" if self.trained_model is not None else "модель не найдена — используется эвристика ⚠️"
        self.lbl_status = ctk.CTkLabel(self, text=f"Статус: Ожидание файла ({model_status})", font=("Arial", 12))
        self.lbl_status.pack(pady=5)

        self.progress = ctk.CTkProgressBar(self, mode="indeterminate")
        self.progress.pack(padx=20, pady=5, fill="x")

        # --- Окно с табулатурой ---
        self.txt_tab = ctk.CTkTextbox(self, font=("Courier New", 12), wrap="none")
        self.txt_tab.pack(padx=20, pady=10, fill="both", expand=True)

        # --- Кнопка сохранения ---
        self.btn_save = ctk.CTkButton(self, text="💾 Сохранить табы в .txt", command=self.save_tab, state="disabled")
        self.btn_save.pack(padx=20, pady=15)

    def try_load_model(self):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, MODEL_FILENAME)

        if not os.path.exists(model_path):
            print(f"Файл модели не найден: {model_path}. Использую эвристику.")
            return None

        try:
            model = StringFretNet().to(self.device)
            model.load_state_dict(torch.load(model_path, map_location=self.device))
            model.eval()
            print(f"Модель {MODEL_FILENAME} успешно загружена.")
            return model
        except Exception as e:
            print(f"Не удалось загрузить {MODEL_FILENAME}: {e}. Использую эвристику.")
            return None

    def select_file(self):
        file_path = filedialog.askopenfilename(
            title="Выберите аудиофайл",
            filetypes=[("Audio Files", "*.mp3 *.wav *.flac *.m4a")]
        )
        if file_path:
            self.selected_audio_path = file_path
            self.lbl_file.configure(text=os.path.basename(file_path), text_color="white")
            self.btn_start.configure(state="normal")
            self.lbl_status.configure(text="Статус: Готов к обработке")

    def start_guitarset_download_thread(self):
        """Запускает загрузку случайного трека из GuitarSet в отдельном потоке."""
        if not HF_DATASETS_AVAILABLE:
            messagebox.showerror("Ошибка", "Модуль 'datasets' не установлен!\nУстановите через: pip install datasets")
            return

        self.btn_select.configure(state="disabled")
        self.btn_guitarset.configure(state="disabled")
        self.btn_start.configure(state="disabled")
        self.progress.start()

        thread = threading.Thread(target=self.download_guitarset_sample)
        thread.daemon = True
        thread.start()

    def download_guitarset_sample(self):
        """Скачивает аудиофайл из GuitarSet с Hugging Face."""
        try:
            self.lbl_status.configure(text="Подключение к Hugging Face GuitarSet...")
            
            # Потоковая загрузка первого элемента из датасета GuitarSet
            ds = load_dataset("jhartquist/guitarset", split="train", streaming=True)
            sample = next(iter(ds))

            audio_data = sample.get("audio")
            if not audio_data:
                raise Exception("Аудиоданные не найдены в примере из датасета.")

            # Сохранение аудио во временную папку
            temp_dir = tempfile.gettempdir()
            saved_wav_path = os.path.join(temp_dir, "guitarset_sample.wav")

            if "bytes" in audio_data and audio_data["bytes"]:
                with open(saved_wav_path, "wb") as f:
                    f.write(audio_data["bytes"])
            elif "path" in audio_data and os.path.exists(audio_data["path"]):
                shutil.copy(audio_data["path"], saved_wav_path)
            else:
                import soundfile as sf
                sf.write(saved_wav_path, audio_data["array"], audio_data["sampling_rate"])

            self.selected_audio_path = saved_wav_path
            self.lbl_file.configure(text="guitarset_sample.wav (HF Dataset)", text_color="#818CF8")
            self.lbl_status.configure(text="Семпл из GuitarSet загружен! Начинаю обработку...")
            
            # Автоматический запуск обработки полученного аудио
            self.process_audio()

        except Exception as e:
            self.lbl_status.configure(text="Ошибка загрузки из GuitarSet!")
            messagebox.showerror("Ошибка GuitarSet", str(e))
            self.progress.stop()
            self.btn_select.configure(state="normal")
            self.btn_guitarset.configure(state="normal")

    def start_processing_thread(self):
        self.btn_start.configure(state="disabled")
        self.btn_select.configure(state="disabled")
        self.btn_guitarset.configure(state="disabled")
        self.progress.start()

        thread = threading.Thread(target=self.process_audio)
        thread.daemon = True
        thread.start()

    def load_audio_for_model(self, wav_path):
        try:
            waveform, sr = torchaudio.load(wav_path)
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            if sr != TARGET_SR:
                waveform = torchaudio.functional.resample(waveform, sr, TARGET_SR)
            return waveform.squeeze(0)
        except Exception as e:
            print(f"Не удалось загрузить аудио для модели: {e}")
            return None

    def process_audio(self):
        try:
            from basic_pitch.inference import predict_and_save
            from basic_pitch import ICASSP_2022_MODEL_PATH

            script_dir = os.path.dirname(os.path.abspath(__file__))
            out_demucs_dir = os.path.join(script_dir, "output_demucs")
            out_midi_dir = os.path.join(script_dir, "output_midi")

            shutil.rmtree(out_demucs_dir, ignore_errors=True)
            shutil.rmtree(out_midi_dir, ignore_errors=True)

            os.makedirs(out_demucs_dir, exist_ok=True)
            os.makedirs(out_midi_dir, exist_ok=True)

            python_exe = sys.executable

            # 1. Изоляция гитары через Demucs
            self.lbl_status.configure(text="Шаг 1/3: Вырезаем гитару через Demucs...")
            cmd_demucs = f'"{python_exe}" -m demucs.separate --two-stems=other -o "{out_demucs_dir}" "{self.selected_audio_path}"'

            result_demucs = subprocess.run(cmd_demucs, shell=True, cwd=script_dir)
            if result_demucs.returncode != 0:
                raise Exception("Ошибка при выполнении Demucs.")

            file_name = os.path.splitext(os.path.basename(self.selected_audio_path))[0]
            isolated_wav = os.path.join(out_demucs_dir, "htdemucs", file_name, "other.wav")

            if not os.path.exists(isolated_wav):
                raise Exception(f"Файл гитарной дорожки не найден по пути:\n{isolated_wav}")

            # 2. Транскрипция через Basic Pitch
            self.lbl_status.configure(text="Шаг 2/3: Переводим аудио в MIDI...")
            predict_and_save(
                audio_path_list=[isolated_wav],
                output_directory=out_midi_dir,
                save_midi=True,
                sonify_midi=False,
                save_model_outputs=False,
                save_notes=False,
                model_or_model_path=ICASSP_2022_MODEL_PATH
            )

            midi_files = [f for f in os.listdir(out_midi_dir) if f.endswith('.mid')]
            if not midi_files:
                raise Exception("MIDI файл не был сгенерирован.")

            midi_files.sort(key=lambda x: os.path.getmtime(os.path.join(out_midi_dir, x)), reverse=True)
            midi_path = os.path.join(out_midi_dir, midi_files[0])

            # 3. Преобразование MIDI в табулатуру
            if self.trained_model is not None:
                self.lbl_status.configure(text="Шаг 3/3: Генерация табулатуры (модель GuitarSet)...")
            else:
                self.lbl_status.configure(text="Шаг 3/3: Генерация табулатуры (эвристика)...")

            audio_tensor = None
            if self.trained_model is not None:
                audio_tensor = self.load_audio_for_model(isolated_wav)

            tab_text = midi_to_tab_text(
                midi_path,
                audio_tensor=audio_tensor,
                model=self.trained_model,
                device=self.device,
            )

            # Вывод результата в интерфейс
            self.txt_tab.delete("1.0", "end")
            self.txt_tab.insert("1.0", tab_text)

            self.lbl_status.configure(text="Статус: Готово! 🎉")
            self.btn_save.configure(state="normal")

        except Exception as e:
            self.lbl_status.configure(text="Ошибка при обработке!")
            messagebox.showerror("Ошибка", str(e))
        finally:
            self.progress.stop()
            self.btn_start.configure(state="normal")
            self.btn_select.configure(state="normal")
            self.btn_guitarset.configure(state="normal")

    def save_tab(self):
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


if __name__ == "__main__":
    app = GuitarTabApp()
    app.mainloop()