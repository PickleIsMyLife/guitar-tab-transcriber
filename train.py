import os
import glob
import io
import random

import torch
import torch.nn as nn
import torchaudio
import soundfile as sf
from datasets import load_dataset, Audio

# ---------------------------------------------------------------------------
# 1. Локальная загрузка GuitarSet (без скачивания с hub, без torchcodec)
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GUITARSET_DIR = os.path.join(BASE_DIR, "guitarset_data")


def load_local_guitarset():
    parquet_files = sorted(glob.glob(os.path.join(GUITARSET_DIR, "**", "*.parquet"), recursive=True))
    if not parquet_files:
        raise FileNotFoundError(f"Не нашёл .parquet файлов в {GUITARSET_DIR}")
    ds = load_dataset("parquet", data_files=parquet_files, split="train")
    ds = ds.cast_column("audio_mono_mic", Audio(decode=False))
    return ds


# ---------------------------------------------------------------------------
# 2. Извлечение обучающих примеров: окно спектрограммы -> (струна, лад)
#    Используем РЕАЛЬНУЮ разметку GuitarSet (notes[].string, notes[].midi),
#    а не фиктивные нулевые метки, как было раньше.
# ---------------------------------------------------------------------------
TARGET_SR = 16000
WINDOW_SEC = 0.2  # окно вокруг атаки ноты
N_STRINGS = 6
N_FRETS = 22  # лады 0..21

# Стандартный строй, низкая -> высокая струна (совпадает с STRING_PITCHES
# в app.py, только в обратном порядке индексов).
STRING_BASE_MIDI = [40, 45, 50, 55, 59, 64]  # E A D G B e

mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=TARGET_SR, n_fft=1024, hop_length=256, n_mels=64
)


def decode_audio(row, column="audio_mono_mic"):
    raw = row[column]["bytes"]
    audio_array, sr = sf.read(io.BytesIO(raw), dtype="float32")
    if audio_array.ndim > 1:  # стерео -> моно
        audio_array = audio_array.mean(axis=1)
    tensor = torch.from_numpy(audio_array).unsqueeze(0)
    if sr != TARGET_SR:
        tensor = torchaudio.functional.resample(tensor, sr, TARGET_SR)
    return tensor.squeeze(0)


def build_examples(dataset, max_tracks=20, max_notes_per_track=200):
    """Возвращает список (mel_spec[1,64,T], string_idx, fret_idx)."""
    examples = []
    n_tracks = min(max_tracks, len(dataset))
    window_len = int(WINDOW_SEC * TARGET_SR)

    for i in range(n_tracks):
        row = dataset[i]
        try:
            audio = decode_audio(row)
        except Exception as e:
            print(f"Пропускаю трек {i}: не удалось декодировать аудио ({e})")
            continue

        notes = list(row["notes"])
        random.shuffle(notes)

        for note in notes[:max_notes_per_track]:
            onset_sample = int(note["onset_s"] * TARGET_SR)
            end_sample = onset_sample + window_len
            if end_sample > audio.shape[0]:
                continue

            string_idx = int(note["string"])
            if not (0 <= string_idx < N_STRINGS):
                continue

            fret = int(round(note["midi"])) - STRING_BASE_MIDI[string_idx]
            if not (0 <= fret < N_FRETS):
                continue

            snippet = audio[onset_sample:end_sample].unsqueeze(0)
            spec = mel_transform(snippet)  # [1, 64, T]
            spec = torch.log(spec + 1e-6)
            examples.append((spec, string_idx, fret))

        print(f"Трек {i + 1}/{n_tracks}: накоплено примеров — {len(examples)}")

    return examples


# ---------------------------------------------------------------------------
# 3. Модель: свёртки + две головы (струна, лад)
# ---------------------------------------------------------------------------
class StringFretNet(nn.Module):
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


# ---------------------------------------------------------------------------
# 4. Обучение
# ---------------------------------------------------------------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Обучение будет проходить на: {device}")

    print("Загрузка локального датасета GuitarSet...")
    dataset = load_local_guitarset()
    print(f"Треков в датасете: {len(dataset)}")

    print("\nПодготовка обучающих примеров из разметки notes[]...")
    # max_tracks=20 — для быстрой проверки, что всё работает.
    # Когда убедишься, что пайплайн ок — подними до len(dataset) (360).
    examples = build_examples(dataset, max_tracks=20)
    print(f"\nВсего примеров: {len(examples)}")
    if not examples:
        raise RuntimeError("Не удалось собрать ни одного примера — проверь разметку/пути.")

    max_t = max(spec.shape[-1] for spec, _, _ in examples)

    def pad(spec):
        return torch.nn.functional.pad(spec, (0, max_t - spec.shape[-1]))

    model = StringFretNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    epochs = 5
    batch_size = 16

    for epoch in range(epochs):
        random.shuffle(examples)
        total_loss = 0.0
        n_batches = 0

        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            specs = torch.stack([pad(s) for s, _, _ in batch]).to(device)
            strings = torch.tensor([s for _, s, _ in batch], dtype=torch.long).to(device)
            frets = torch.tensor([f for _, _, f in batch], dtype=torch.long).to(device)

            optimizer.zero_grad()
            string_logits, fret_logits = model(specs)
            loss = criterion(string_logits, strings) + criterion(fret_logits, frets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        print(f"Эпоха {epoch + 1}/{epochs} — loss: {total_loss / max(n_batches, 1):.4f}")

    torch.save(model.state_dict(), os.path.join(BASE_DIR, "string_fret_model.pth"))
    print("\n🎉 Модель сохранена в string_fret_model.pth")


if __name__ == "__main__":
    main()