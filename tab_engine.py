"""Общее ядро конвертации аудио в гитарную табулатуру.

Используется и desktop-приложением (app.py), и веб-бэкендом (web/server.py).
Пайплайн: Demucs (выделение гитары) -> Basic Pitch (аудио -> MIDI) ->
разбор нот с учётом времени -> квантованная ритм-сетка -> ASCII-табулатура
и, опционально, Guitar Pro (.gp5).
"""
import os
import sys
import shutil
import subprocess
import itertools

import mido

# На Windows stdout/stderr иногда привязаны к консоли с кодировкой cp1252
# (например, при запуске без реального терминала — под uvicorn/pythonw).
# basic_pitch печатает в stdout эмодзи (например, 🚨) и падает с
# UnicodeEncodeError на такой кодировке. Переключаем потоки на UTF-8 до того,
# как basic_pitch будет импортирован и что-либо напечатает.
for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

# ---------------------------------------------------------------------------
# Ноты стандартного строя гитары (E2, A2, D3, G3, B3, E4)
# ---------------------------------------------------------------------------
STRING_PITCHES = [64, 59, 55, 50, 45, 40]  # e, B, G, D, A, E
STRING_NAMES = ["e", "B", "G", "D", "A", "E"]

DEMUCS_MODEL = "htdemucs_6s"  # 6-стемовая модель: drums/bass/other/vocals/guitar/piano
DEMUCS_STEM = "guitar"

DEFAULT_BPM = 120

# ---------------------------------------------------------------------------
# Параметры Basic Pitch, подобранные под гитару (дефолты рассчитаны на любой
# инструмент — от рояля до вокала — и для гитары не оптимальны):
#   - частотный диапазон ограничен реальным диапазоном грифа (STRING_PITCHES
#     +/- запас), чтобы модель не цепляла бас/киками просочившиеся артефакты
#     после Demucs как "ноты" далеко за пределами того, что вообще можно
#     сыграть на этих 6 струнах;
#   - minimum_note_length уменьшена (дефолт 127.7 мс — это примерно восьмая
#     при 60 BPM), чтобы не терять быстрые пассажи 16-ми/32-ми;
#   - onset_threshold немного снижен — гитарная атака при овердрайве или
#     мягком щипке даёт менее резкий фронт, чем у рояля, дефолт 0.5 иногда
#     "проглатывает" тихие ноты.
# ---------------------------------------------------------------------------
def _midi_to_hz(midi_note):
    return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))


BASIC_PITCH_ONSET_THRESHOLD = 0.4
BASIC_PITCH_FRAME_THRESHOLD = 0.3
BASIC_PITCH_MIN_NOTE_LENGTH_MS = 58.0
BASIC_PITCH_MIN_FREQUENCY_HZ = _midi_to_hz(min(STRING_PITCHES) - 2)  # чуть ниже открытой E2
BASIC_PITCH_MAX_FREQUENCY_HZ = _midi_to_hz(max(STRING_PITCHES) + 21 + 3)  # выше 21-го лада на e
GRID_SUBDIVISIONS_PER_BEAT = 4  # 16-е доли
COLUMNS_PER_BAR = 16  # такт в размере 4/4 при 16-й сетке
CHORD_TOLERANCE_SEC = 0.04  # ноты в пределах этого окна считаем аккордом
MAX_REST_COLUMNS = 32  # ограничение на длину паузы (иначе пустое интро съедает всю табулатуру)

MAX_COMFORTABLE_SPAN = 4  # растяжка по ладам, которую можно взять одной рукой без барре
MAX_CHORD_SEARCH_COMBINATIONS = 20000  # предохранитель от комбинаторного взрыва на "аккордах" из шума


class PipelineError(Exception):
    """Ошибка на конкретном шаге пайплайна, с понятным текстом для пользователя."""


# ---------------------------------------------------------------------------
# Подбор позиции (струна, лад) для ноты
# ---------------------------------------------------------------------------
def get_candidate_positions(note):
    """Возвращает все возможные (струна, лад) для данной MIDI-ноты."""
    candidates = []
    for string_idx, base_pitch in enumerate(STRING_PITCHES):
        fret = note - base_pitch
        if 0 <= fret <= 21:
            candidates.append((string_idx, fret))
    return candidates


def choose_best_position(note, last_fret, taken_strings=None):
    """
    Выбирает наиболее играбельную позицию из всех возможных:
    - минимизирует расстояние по ладам от предыдущей ноты;
    - при прочих равных слегка предпочитает более низкие лады;
    - если задан taken_strings, исключает уже занятые в этом аккорде струны.
    """
    candidates = get_candidate_positions(note)
    if taken_strings:
        candidates = [c for c in candidates if c[0] not in taken_strings]
    if not candidates:
        return None, None

    def score(candidate):
        string_idx, fret = candidate
        fret_distance = abs(fret - last_fret) if last_fret is not None else 0
        comfort_penalty = fret * 0.05
        return fret_distance + comfort_penalty

    string_idx, fret = min(candidates, key=score)
    return string_idx, fret


def pitch_to_fret(note):
    """Оставлено для обратной совместимости: выбор без учёта контекста."""
    candidates = get_candidate_positions(note)
    if not candidates:
        return None, None
    return candidates[0]


def _chord_cost(assignment, last_fret):
    """Оценка играбельности одного варианта расстановки аккорда по грифу."""
    frets = [f for _, f in assignment]
    fretted = [f for f in frets if f > 0]  # открытые струны не требуют пальца — не в счёт растяжки

    if fretted:
        span = max(fretted) - min(fretted)
    else:
        span = 0
    # За растяжку больше "рабочей" зоны (обычно 4 лада — один палец на лад)
    # штраф резко растёт: такой аккорд одной рукой физически не взять.
    span_penalty = span if span <= MAX_COMFORTABLE_SPAN else MAX_COMFORTABLE_SPAN + (span - MAX_COMFORTABLE_SPAN) * 4

    anchor = last_fret if last_fret is not None else (sum(fretted) / len(fretted) if fretted else 0)
    position_penalty = sum(abs(f - anchor) for f in frets) / len(frets)

    comfort_penalty = sum(f * 0.03 for f in frets)

    return span_penalty * 3 + position_penalty + comfort_penalty


def choose_chord_positions(notes, last_fret):
    """Подбирает (струна, лад) для каждой ноты аккорда так, чтобы вся форма была
    физически играбельной одной рукой — в отличие от пер-нотного жадного выбора,
    который мог поставить одну ноту на 2-й лад, а другую на 15-й одновременно.
    """
    unique_notes = sorted(set(notes), reverse=True)
    per_note_candidates = [(n, get_candidate_positions(n)) for n in unique_notes]
    per_note_candidates = [(n, c) for n, c in per_note_candidates if c]
    if not per_note_candidates:
        return {}

    notes_sorted, candidate_lists = zip(*per_note_candidates)

    combo_count = 1
    for c in candidate_lists:
        combo_count *= len(c)

    best_assignment = None
    if combo_count <= MAX_CHORD_SEARCH_COMBINATIONS:
        best_cost = None
        for combo in itertools.product(*candidate_lists):
            strings_used = [s for s, _ in combo]
            if len(set(strings_used)) != len(strings_used):
                continue  # две ноты аккорда не могут звучать на одной струне одновременно
            cost = _chord_cost(combo, last_fret)
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_assignment = combo

    if best_assignment is None:
        # Аккорд слишком велик для полного перебора (или перебор ничего не нашёл,
        # например все струны конфликтуют) — откатываемся на старый жадный подбор.
        taken = set()
        result = {}
        running_fret = last_fret
        for note in notes_sorted:
            string_idx, fret = choose_best_position(note, running_fret, taken)
            if string_idx is None:
                continue
            taken.add(string_idx)
            result[string_idx] = fret
            running_fret = fret
        return result

    return {string_idx: fret for string_idx, fret in best_assignment}


# ---------------------------------------------------------------------------
# Определение реального темпа трека
# ---------------------------------------------------------------------------
# Basic Pitch темп аудио не анализирует вообще: параметр midi_tempo просто
# фиксированно прописывается в выходной MIDI (pretty_midi.PrettyMIDI(
# initial_tempo=midi_tempo)), по умолчанию 120. Поэтому раньше вся наша
# ритм-сетка квантовалась под "120 BPM" почти для любой песни, что для
# треков с другим темпом сдвигало такты и портило квантование. Определяем
# темп сами по оригинальному аудио (до Demucs — там ещё есть барабаны/бас,
# по которым librosa считает пульс куда надёжнее, чем по одной гитаре) и
# передаём его дальше и в Basic Pitch, и в построение сетки.
MIN_REASONABLE_BPM = 55
MAX_REASONABLE_BPM = 200


def detect_tempo(audio_path, fallback_bpm=DEFAULT_BPM):
    """Определяет темп аудиофайла через librosa. При любой ошибке — fallback_bpm."""
    try:
        import librosa
    except ImportError:
        return fallback_bpm

    try:
        y, sr = librosa.load(audio_path, sr=None, mono=True)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        bpm = float(tempo.item() if hasattr(tempo, "item") else tempo)
    except Exception:
        return fallback_bpm

    if bpm <= 0:
        return fallback_bpm

    # Трекеры бита нередко ошибаются в 2 раза (путают долю и полудолю) —
    # приводим к разумному диапазону темпов удвоением/делением пополам.
    while bpm < MIN_REASONABLE_BPM:
        bpm *= 2
    while bpm > MAX_REASONABLE_BPM:
        bpm /= 2

    return round(bpm)


# ---------------------------------------------------------------------------
# Разбор MIDI в события с абсолютным временем
# ---------------------------------------------------------------------------
def extract_note_events(midi_path):
    """Считывает MIDI-файл и возвращает (events, bpm).

    events — список (onset_sec, note) отсортированный по времени.
    bpm — темп, определённый по первому сообщению set_tempo (иначе DEFAULT_BPM).
    """
    mid = mido.MidiFile(midi_path)
    ticks_per_beat = mid.ticks_per_beat
    tempo = mido.bpm2tempo(DEFAULT_BPM)
    bpm = DEFAULT_BPM
    tempo_seen = False

    abs_time = 0.0
    events = []

    for msg in mido.merge_tracks(mid.tracks):
        abs_time += mido.tick2second(msg.time, ticks_per_beat, tempo)
        if msg.type == "set_tempo":
            tempo = msg.tempo
            if not tempo_seen:
                bpm = round(mido.tempo2bpm(tempo))
                tempo_seen = True
        elif msg.type == "note_on" and msg.velocity > 0:
            events.append((abs_time, msg.note))

    events.sort(key=lambda e: e[0])
    return events, bpm


# ---------------------------------------------------------------------------
# Квантованная ритм-сетка
# ---------------------------------------------------------------------------
def build_rhythm_grid(events, bpm=None):
    """Строит список колонок ритм-сетки (16-е доли) из событий нот.

    Каждая колонка — либо {"rest": True}, либо {"notes": {string_idx: fret}}.
    Одновременные ноты (в пределах CHORD_TOLERANCE_SEC) группируются в аккорд,
    внутри аккорда каждая нота получает свою свободную струну.
    """
    if not events:
        return []

    bpm = bpm or DEFAULT_BPM
    grid_step_sec = 60.0 / bpm / GRID_SUBDIVISIONS_PER_BEAT

    # Группировка одновременных нот в аккорды
    chords = []  # [(onset_sec, [note, note, ...])]
    for onset_sec, note in events:
        if chords and onset_sec - chords[-1][0] <= CHORD_TOLERANCE_SEC:
            chords[-1][1].append(note)
        else:
            chords.append((onset_sec, [note]))

    columns = []
    last_column_index = -1
    last_fret = None

    for onset_sec, notes in chords:
        column_index = round(onset_sec / grid_step_sec)
        rest_columns = column_index - last_column_index - 1
        if rest_columns > 0:
            rest_columns = min(rest_columns, MAX_REST_COLUMNS)
            columns.extend({"rest": True} for _ in range(rest_columns))

        chord_notes = choose_chord_positions(notes, last_fret)

        if chord_notes:
            columns.append({"notes": chord_notes})
            fretted = [f for f in chord_notes.values() if f > 0]
            if fretted:
                # "Память" о положении руки — средний прижатый лад аккорда/ноты.
                last_fret = round(sum(fretted) / len(fretted))
            # Если всё взято на открытых струнах — last_fret не трогаем, чтобы
            # не терять текущую позицию руки на грифе на пустом месте.
        else:
            columns.append({"rest": True})

        last_column_index = len(columns) - 1

    return columns


# ---------------------------------------------------------------------------
# Рендер в ASCII
# ---------------------------------------------------------------------------
def render_ascii_tab(grid, bpm=None):
    """Рендерит ритм-сетку в текстовую табулатуру с тактовыми чертами."""
    if not grid:
        return "Ноты не найдены."

    strings = [[] for _ in range(6)]
    for i, column in enumerate(grid):
        if i > 0 and i % COLUMNS_PER_BAR == 0:
            for s in strings:
                s.append("|")

        if column.get("rest"):
            for s in strings:
                s.append("---")
        else:
            notes = column["notes"]
            for string_idx in range(6):
                if string_idx in notes:
                    strings[string_idx].append(f"-{notes[string_idx]}-")
                else:
                    strings[string_idx].append("---")

    lines = []
    if bpm:
        lines.append(f"Темп: ~{bpm} BPM (сетка — 16-е доли, '|' — такт)")
    for i in range(6):
        lines.append(f"{STRING_NAMES[i]}|" + "".join(strings[i]) + "|")
    return "\n".join(lines)


def midi_to_tab_text(midi_path):
    """Полный путь MIDI -> ASCII-табулатура с ритмом. Основная точка входа."""
    events, bpm = extract_note_events(midi_path)
    grid = build_rhythm_grid(events, bpm)
    return render_ascii_tab(grid, bpm)


# ---------------------------------------------------------------------------
# Прослушивание результата — простой синтез без скачивания сэмплов/soundfont'ов.
# pretty_midi.synthesize() рендерит каждую ноту чистым синусоидальным тоном
# (аддитивный синтез), поэтому звучит не как настоящая гитара, зато работает
# сразу, без внешних библиотек и загрузок — и легко проверить на слух, что
# ноты распознаны верно.
# ---------------------------------------------------------------------------
def synthesize_preview_wav(midi_path, out_wav_path, sample_rate=44100):
    """Синтезирует MIDI в WAV-файл для прослушивания результата."""
    try:
        import pretty_midi
        import soundfile as sf
    except ImportError as e:
        raise PipelineError(f"Не удалось импортировать библиотеки для синтеза звука: {e}") from e

    try:
        midi = pretty_midi.PrettyMIDI(midi_path)
        audio = midi.synthesize(fs=sample_rate)
    except Exception as e:
        raise PipelineError(f"Ошибка синтеза аудио из MIDI: {e}") from e

    if audio.size == 0:
        raise PipelineError("Не из чего синтезировать превью: в MIDI нет нот.")

    sf.write(out_wav_path, audio, sample_rate)
    return out_wav_path


# ---------------------------------------------------------------------------
# Экспорт в Guitar Pro (.gp5) — опционально, если установлен PyGuitarPro
# ---------------------------------------------------------------------------
def guitarpro_available():
    try:
        import guitarpro  # noqa: F401
        return True
    except ImportError:
        return False


def render_guitarpro(grid, bpm, out_path):
    """Записывает ритм-сетку как .gp5 файл. Требует пакет PyGuitarPro."""
    try:
        import guitarpro as gp
    except ImportError as e:
        raise PipelineError(
            "Экспорт в Guitar Pro недоступен: не установлен пакет PyGuitarPro "
            "(pip install PyGuitarPro)."
        ) from e

    if not grid:
        raise PipelineError("Нечего экспортировать: пустая табулатура.")

    song = gp.Song()
    song.tempo = bpm or DEFAULT_BPM
    song.tracks[0].name = "Guitar"

    track = song.tracks[0]

    def ensure_measure(bar_index):
        while len(track.measures) <= bar_index:
            song.newMeasure()
        return track.measures[bar_index]

    for i, column in enumerate(grid):
        bar_index = i // COLUMNS_PER_BAR
        measure = ensure_measure(bar_index)
        voice = measure.voices[0]

        beat = gp.Beat(voice)
        beat.duration = gp.Duration(value=16)

        if column.get("rest"):
            beat.status = gp.BeatStatus.rest
        else:
            beat.status = gp.BeatStatus.normal
            notes = []
            for string_idx, fret in column["notes"].items():
                note = gp.Note(beat, string=string_idx + 1, value=fret, type=gp.NoteType.normal)
                notes.append(note)
            beat.notes = notes

        voice.beats.append(beat)

    gp.write(song, out_path)
    return out_path


# ---------------------------------------------------------------------------
# Полный пайплайн: аудио -> табулатура
# ---------------------------------------------------------------------------
def run_pipeline(audio_path, work_dir, progress_cb=None, cancel_event=None):
    """Запускает полный пайплайн Demucs -> Basic Pitch -> ритм-сетка -> табы.

    progress_cb(step, total_steps, message) вызывается на каждом шаге.
    cancel_event (threading.Event) — если установлен между шагами, обработка
    прерывается с PipelineError("Отменено пользователем").

    Возвращает dict(tab_text, midi_path, grid, bpm, isolated_wav_path,
    preview_wav_path, gp5_available).
    """
    total_steps = 4

    def report(step, message):
        if progress_cb:
            progress_cb(step, total_steps, message)

    def check_cancelled():
        if cancel_event is not None and cancel_event.is_set():
            raise PipelineError("Отменено пользователем.")

    out_demucs_dir = os.path.join(work_dir, "output_demucs")
    out_midi_dir = os.path.join(work_dir, "output_midi")

    shutil.rmtree(out_demucs_dir, ignore_errors=True)
    shutil.rmtree(out_midi_dir, ignore_errors=True)
    os.makedirs(out_demucs_dir, exist_ok=True)
    os.makedirs(out_midi_dir, exist_ok=True)

    python_exe = sys.executable

    # --- Шаг 1a: определяем реальный темп по оригинальному аудио -----------
    # Делаем это до Demucs: в исходном миксе ещё есть барабаны/бас, по которым
    # librosa куда надёжнее считает пульс, чем по одной гитаре после разделения.
    check_cancelled()
    report(1, "Определяем темп трека...")
    detected_bpm = detect_tempo(audio_path)

    # --- Шаг 1b: выделение гитары через Demucs -----------------------------
    # htdemucs_6s — 6-стемовая модель с отдельным источником "guitar", в отличие
    # от 4-стемовой htdemucs, где гитара тонет в общей свалке "other" вместе
    # с любыми клавишными/синтами. Отдельный стем даёт заметно более чистый
    # вход для Basic Pitch и меньше посторонних/ложных нот на выходе.
    check_cancelled()
    report(1, f"Вырезаем гитару через Demucs (~{detected_bpm} BPM, 6-стемовая модель)...")

    cmd_demucs = [
        python_exe, "-m", "demucs.separate",
        "-n", DEMUCS_MODEL,
        "--two-stems", DEMUCS_STEM,
        "-o", out_demucs_dir,
        audio_path,
    ]
    proc = subprocess.Popen(cmd_demucs, cwd=work_dir)
    while proc.poll() is None:
        if cancel_event is not None and cancel_event.is_set():
            proc.terminate()
            raise PipelineError("Отменено пользователем.")
        try:
            proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            continue
    if proc.returncode != 0:
        raise PipelineError(
            f"Demucs завершился с ошибкой (код {proc.returncode}). "
            "Проверьте, что аудиофайл не повреждён."
        )

    file_name = os.path.splitext(os.path.basename(audio_path))[0]
    isolated_wav = os.path.join(out_demucs_dir, DEMUCS_MODEL, file_name, f"{DEMUCS_STEM}.wav")
    if not os.path.exists(isolated_wav):
        raise PipelineError(f"Demucs не создал ожидаемый файл дорожки:\n{isolated_wav}")

    # --- Шаг 2: транскрипция через Basic Pitch -----------------------------
    check_cancelled()
    report(2, "Переводим аудио в MIDI (Basic Pitch)...")
    try:
        from basic_pitch.inference import predict_and_save
        from basic_pitch import ICASSP_2022_MODEL_PATH
    except ImportError as e:
        raise PipelineError(f"Не удалось импортировать basic_pitch: {e}") from e

    try:
        predict_and_save(
            audio_path_list=[isolated_wav],
            output_directory=out_midi_dir,
            save_midi=True,
            sonify_midi=False,
            save_model_outputs=False,
            save_notes=False,
            model_or_model_path=ICASSP_2022_MODEL_PATH,
            onset_threshold=BASIC_PITCH_ONSET_THRESHOLD,
            frame_threshold=BASIC_PITCH_FRAME_THRESHOLD,
            minimum_note_length=BASIC_PITCH_MIN_NOTE_LENGTH_MS,
            minimum_frequency=BASIC_PITCH_MIN_FREQUENCY_HZ,
            maximum_frequency=BASIC_PITCH_MAX_FREQUENCY_HZ,
            midi_tempo=detected_bpm,
        )
    except Exception as e:
        raise PipelineError(f"Ошибка Basic Pitch при транскрипции в MIDI: {e}") from e

    midi_files = [f for f in os.listdir(out_midi_dir) if f.endswith(".mid")]
    if not midi_files:
        raise PipelineError("Basic Pitch не сгенерировал MIDI-файл.")
    midi_files.sort(key=lambda x: os.path.getmtime(os.path.join(out_midi_dir, x)), reverse=True)
    midi_path = os.path.join(out_midi_dir, midi_files[0])

    # --- Шаг 3: анализ ритма и построение табулатуры -----------------------
    check_cancelled()
    report(3, "Анализируем ритм и строим табулатуру...")
    try:
        events, _ = extract_note_events(midi_path)
        # Используем реально определённый темп, а не то, что записано в MIDI —
        # Basic Pitch туда всегда пишет ровно то значение, что мы сами передали
        # через midi_tempo (detected_bpm), так что это то же самое число, но
        # без лишнего доверия к round-trip через файл.
        bpm = detected_bpm
        grid = build_rhythm_grid(events, bpm)
        tab_text = render_ascii_tab(grid, bpm)
    except Exception as e:
        raise PipelineError(f"Ошибка при разборе MIDI/построении табулатуры: {e}") from e

    # Синтез превью для прослушивания — не критичен: если не получилось,
    # табулатура всё равно готова, просто без аудио-превью.
    preview_wav_path = None
    try:
        preview_wav_path = synthesize_preview_wav(midi_path, os.path.join(work_dir, "preview.wav"))
    except PipelineError:
        preview_wav_path = None

    # --- Готово -------------------------------------------------------------
    report(4, "Готово!")

    return {
        "tab_text": tab_text,
        "midi_path": midi_path,
        "grid": grid,
        "bpm": bpm,
        "isolated_wav_path": isolated_wav,
        "preview_wav_path": preview_wav_path,
        "gp5_available": guitarpro_available(),
    }
