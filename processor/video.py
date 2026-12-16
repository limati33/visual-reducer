import cv2
import numpy as np
import os
import time
import inspect
import subprocess # для запуска FFmpeg
from sklearn.cluster import MiniBatchKMeans
from utils.input_utils import print_progress
# Импортируем всё необходимое для логирования и отчёта
from utils.logging_utils import (
    OUTPUT_DIR, GREEN, RESET, YELLOW,
    EFFECT_NAMES,
    log_error
)
from utils.palette_utils import save_palette_image
from processor.effects import get_effect
from processor.frame_schedule import FrameSchedule

# Эффекты, которые устроены «по цветам палитры» (проходят по каждому цвету/области).
# На сырых кадрах (режим «без ограничения цветов») они работают минуты на кадр,
# поэтому ТОЛЬКО перед ними кадр быстро сводится к небольшому числу цветов.
PALETTE_ONLY_EFFECTS = {35, 49, 58, 59, 60}
NOLIMIT_FALLBACK_COLORS = 24

# Доп. зависимости для контроля памяти (необязательная, graceful fallback)
try:
    import psutil
    _HAVE_PSUTIL = True
except Exception:
    _HAVE_PSUTIL = False


def _human_size(bytes_val):
    """Простая функция для красивого отображения байт."""
    if bytes_val is None:
        return "N/A"
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes_val < 1024.0:
            return f"{bytes_val:3.1f} {unit}"
        bytes_val /= 1024.0
    return f"{bytes_val:.1f} PB"


# ---- Вспомогательные функции для режима/цепочек эффектов ----
def _quick_quantize(img, k=NOLIMIT_FALLBACK_COLORS):
    """Быстрое сведение кадра к k цветам (только для эффектов, требующих палитру)."""
    flat = img.reshape(-1, 3)
    step = max(1, flat.shape[0] // 20_000)
    sample = flat[::step].astype(np.float32)
    km = MiniBatchKMeans(n_clusters=min(k, len(sample)), batch_size=4096,
                         random_state=0, n_init=1).fit(sample)
    labels = km.predict(flat.astype(np.float32))
    return np.uint8(km.cluster_centers_)[labels].reshape(img.shape)


_warned_palette_only = set()


def _call_effect(mode_num, img, w, h, out_dir, base_name, palette):
    """
    Вызывает эффект по номеру. palette передаётся только тем, кто её принимает.
    Если палитры нет (режим «без ограничения цветов»), а эффект работает только
    по цветам палитры — кадр перед ним сводится к небольшому числу цветов.
    """
    fn = get_effect(mode_num)
    if palette is None and mode_num in PALETTE_ONLY_EFFECTS:
        if mode_num not in _warned_palette_only:
            _warned_palette_only.add(mode_num)
            print(f"\n{YELLOW}Эффект {mode_num} ({EFFECT_NAMES.get(mode_num, '?')}) работает по цветам: "
                  f"перед ним кадр сводится к {NOLIMIT_FALLBACK_COLORS} цветам.{RESET}")
        img = _quick_quantize(img)
    sig = inspect.signature(fn)
    accepts_palette = 'palette' in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_palette:
        return fn(img, w, h, out_dir, base_name, palette=palette)
    return fn(img, w, h, out_dir, base_name)


def apply_mode_sequence(img_in, mode_item, w, h, out_dir, base_name, palette=None):
    """
    Применяет один режим (int) или цепочку (tuple/list). Кадр — RGB uint8.
    out_dir для видео обычно None: эффекты не должны писать файлы на каждый кадр.
    """
    if isinstance(mode_item, int):
        return _call_effect(mode_item, img_in, w, h, out_dir, base_name, palette)

    if isinstance(mode_item, (list, tuple)):
        img = img_in
        for m in mode_item:
            img = _call_effect(m, img, w, h, out_dir, base_name, palette)
            if isinstance(img, list):
                return img
        return img

    return img_in


def format_mode_tag(mode_item):
    """Возвращает короткую метку для имени папки: m9 или m9+12 или alt-5+r+12"""
    if isinstance(mode_item, FrameSchedule):
        return mode_item.tag()
    if isinstance(mode_item, (list, tuple)):
        return "m" + "+".join(str(int(m)) for m in mode_item)
    return "m" + str(int(mode_item))


def format_effect_name(mode_item):
    """Человекочитаемое имя для отчёта: 'Пластик + Свеча'"""
    if isinstance(mode_item, FrameSchedule):
        return "Эффект на каждый кадр: " + mode_item.describe(EFFECT_NAMES)
    if isinstance(mode_item, (list, tuple)):
        return " + ".join(EFFECT_NAMES.get(int(m), f"Эффект{m}") for m in mode_item)
    return EFFECT_NAMES.get(int(mode_item), f"Эффект{mode_item}")


# ---- Основная функция ----
def process_video(video_path, n_colors, scale, blur_strength, mode):
    base_name = os.path.splitext(os.path.basename(video_path))[0]
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")

    # Формирование тега режима / имени папки
    mode_tag = format_mode_tag(mode)
    colors_label = "nolimit" if n_colors is None else n_colors
    effect_name_tag = f"_c{colors_label}_b{blur_strength}_{mode_tag}"
    out_dir = os.path.join(OUTPUT_DIR, f"{base_name}_{timestamp}{effect_name_tag}_VIDEO")
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Не удалось открыть видео: {video_path}")

    # Свойства видео
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # Новый размер
    new_w, new_h = int(orig_w * scale), int(orig_h * scale)

    # Временный файл (AVI)
    temp_path = os.path.join(out_dir, f"{base_name}_temp.avi")
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    out = cv2.VideoWriter(temp_path, fourcc, fps if fps > 0 else 30.0, (new_w, new_h))

    print(f"\n{YELLOW}Обработка видео: {total_frames} кадров, {fps:.2f} FPS{RESET}")
    print(f"Размер: {orig_w}x{orig_h} -> {new_w}x{new_h}")

    # --- ЭТАП 1: палитра (только если число цветов ограничено) ---
    kmeans = None
    palette = None
    if n_colors is None:
        print(f"{YELLOW}Без ограничения цветов: кадры идут в эффекты как есть, без квантования.{RESET}")
    else:
        print_progress(1, prefix="Анализ палитры... ")

        # Пытаемся взять кадр из середины; fallback — первый
        cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2 if total_frames > 0 else 0)
        ret, sample_frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, sample_frame = cap.read()
        if not ret:
            raise IOError("Не удалось прочитать ни одного кадра для анализа палитры.")

        # OpenCV читает BGR, а эффекты и палитра работают в RGB
        sample_frame = cv2.cvtColor(sample_frame, cv2.COLOR_BGR2RGB)
        if scale != 1.0:
            sample_frame = cv2.resize(sample_frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # Обучаем KMeans один раз (палитра для всего видео)
        pixels = sample_frame.reshape(-1, 3).astype(np.float32)
        try:
            kmeans = MiniBatchKMeans(n_clusters=n_colors, batch_size=100_000, random_state=42, n_init='auto')
        except TypeError:
            kmeans = MiniBatchKMeans(n_clusters=n_colors, batch_size=100_000, random_state=42, n_init=3)
        kmeans.fit(pixels)
        palette = np.uint8(kmeans.cluster_centers_)

    # Возвращаемся в начало
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Режим «эффект на каждый кадр»
    schedule = mode if isinstance(mode, FrameSchedule) else None
    if schedule is not None:
        schedule.reset()
        print(f"{YELLOW}Эффекты по кадрам: {schedule.describe(EFFECT_NAMES)}{RESET}")
    frame_log = []          # (номер кадра, номер эффекта или 0 при сбое)
    failed_effects = set()

    # --- ЭТАП 2: Покадровая обработка ---
    start_time = time.time()
    processed_count = 0
    from collections import deque
    times = deque(maxlen=30)
    peak_mem = 0
    proc = psutil.Process(os.getpid()) if _HAVE_PSUTIL else None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_start = time.time()
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # ресайз + blur
            if scale != 1.0:
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
            if blur_strength > 0:
                k = int((blur_strength * 2 + 1)) | 1
                frame = cv2.GaussianBlur(frame, (k, k), 0)

            # квантование через заранее обученную палитру (если цвета ограничены)
            if kmeans is not None:
                frame_pixels = frame.reshape(-1, 3).astype(np.float32)
                labels = kmeans.predict(frame_pixels)
                quantized = palette[labels].reshape(frame.shape)
            else:
                quantized = frame

            # эффект этого кадра: один и тот же или по расписанию
            if schedule is not None:
                frame_mode = schedule.pick(processed_count)
            else:
                frame_mode = mode

            # применяем эффект/цепочку эффектов
            if schedule is not None:
                try:
                    art_frame = apply_mode_sequence(quantized, frame_mode, new_w, new_h, None,
                                                    f"frame_{processed_count}", palette=palette)
                    frame_log.append((processed_count, frame_mode))
                except Exception as e:       # один сбойный эффект не должен губить всё видео
                    if frame_mode not in failed_effects:
                        failed_effects.add(frame_mode)
                        print(f"\n{YELLOW}Эффект {frame_mode} дал ошибку ({type(e).__name__}: {e}) — "
                              f"такие кадры остаются без эффекта.{RESET}")
                    art_frame = quantized
                    frame_log.append((processed_count, 0))
            else:
                art_frame = apply_mode_sequence(quantized, frame_mode, new_w, new_h, None,
                                                f"frame_{processed_count}", palette=palette)

            # если эффект вернул список — берем первый (или fallback)
            if isinstance(art_frame, list):
                art_frame = art_frame[0] if art_frame else quantized

            if art_frame is None:
                art_frame = quantized

            # приводим к корректному виду для VideoWriter
            if art_frame.dtype != np.uint8:
                art_frame = np.clip(art_frame, 0, 255).astype(np.uint8)
            if art_frame.shape[1] != new_w or art_frame.shape[0] != new_h:
                art_frame = cv2.resize(art_frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

            if art_frame.ndim == 2:
                art_frame = cv2.cvtColor(art_frame, cv2.COLOR_GRAY2RGB)
            out.write(cv2.cvtColor(art_frame, cv2.COLOR_RGB2BGR))
            processed_count += 1

            # память
            if proc is not None:
                try:
                    mem = proc.memory_info().rss
                    if mem > peak_mem:
                        peak_mem = mem
                except Exception:
                    pass

            frame_time = time.time() - frame_start
            times.append(frame_time)
            elapsed = time.time() - start_time
            avg_frame_time = sum(times) / len(times) if len(times) > 0 else (elapsed / processed_count if processed_count else 0.0)
            fps_proc = 1.0 / avg_frame_time if avg_frame_time > 0 else 0.0
            if processed_count % 10 == 0 or processed_count == 1:
                percent = (processed_count / total_frames) * 100 if total_frames > 0 else 0.0
                eta = (total_frames - processed_count) * avg_frame_time if (total_frames > 0 and avg_frame_time > 0) else 0
                print(f"\rОбработано: {processed_count}/{total_frames} [{percent:.1f}%] | FPS: {fps_proc:.2f} | ETA: {int(eta)}с", end="")

    except KeyboardInterrupt:
        print(f"\n{YELLOW}Прервано пользователем. Сохраняем то, что успели...{RESET}")
    finally:
        cap.release()
        out.release()
        cv2.destroyAllWindows()

    duration = time.time() - start_time

    # --- ЭТАП 3: Финальное сжатие FFmpeg ---
    out_path = os.path.join(out_dir, f"{base_name}_processed.mp4")

    if os.path.exists(temp_path) and processed_count > 0:
        print(f"\n{YELLOW}--- ФИНАЛЬНОЕ СЖАТИЕ (FFmpeg) ---{RESET}")
        ffmpeg_command = [
            'ffmpeg', '-i', temp_path, '-i', video_path,
            '-map', '0:v:0', '-map', '1:a?',
            '-c:v', 'libx264', '-crf', '18',
            '-preset', 'fast', '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-shortest',
            out_path, '-y'
        ]
        raw_path = os.path.join(out_dir, f"{base_name}_processed_raw.avi")
        try:
            print("Запуск FFmpeg...")
            res = subprocess.run(ffmpeg_command, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.PIPE, text=True, errors="replace")
            if res.returncode != 0 and not (res.stderr or "").strip().startswith("Error opening"):
                # частая причина — звук (нет/битая дорожка): пробуем без него
                print(f"{YELLOW}FFmpeg с ошибкой, пробуем без звука...{RESET}")
                cmd2 = ['ffmpeg', '-i', temp_path, '-c:v', 'libx264', '-crf', '18',
                        '-preset', 'fast', '-pix_fmt', 'yuv420p', out_path, '-y']
                res2 = subprocess.run(cmd2, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.PIPE, text=True, errors="replace")
                if res2.returncode == 0:
                    res = res2
                else:
                    res.stderr = (res.stderr or "") + "\n--- без звука ---\n" + (res2.stderr or "")
            if res.returncode != 0:
                tail = "\n".join((res.stderr or "").strip().splitlines()[-25:])
                raise RuntimeError(f"FFmpeg код {res.returncode}:\n{tail}")
            print(f"{GREEN}Сжатие завершено! Итоговый файл: {out_path}{RESET}")
            os.remove(temp_path)
        except FileNotFoundError as e:
            log_error("FFmpeg не найден. Сжатие невозможно. Установите FFmpeg и добавьте в PATH.", e, video_path, n_colors, blur_strength, mode)
            os.replace(temp_path, raw_path); out_path = raw_path
        except Exception as e:
            log_error("Ошибка при выполнении FFmpeg (подробности ниже). Несжатое видео сохранено как *_processed_raw.avi", e, video_path, n_colors, blur_strength, mode)
            os.replace(temp_path, raw_path); out_path = raw_path

    # финальный размер/битрейт
    final_size = None
    bitrate_kbps = None
    if os.path.exists(out_path):
        try:
            final_size = os.path.getsize(out_path)
            if duration > 0 and processed_count > 0:
                bitrate_kbps = (final_size * 8) / duration / 1000.0
        except Exception:
            final_size = None
            bitrate_kbps = None

    # сохраняем палитру (если она есть), журнал эффектов и отчёт
    palette_path = save_palette_image(palette, f"{base_name}_palette", out_dir) if palette is not None else None

    frames_log_path = None
    usage = {}
    if schedule is not None and frame_log:
        frames_log_path = os.path.join(out_dir, f"{base_name}_frames.txt")
        with open(frames_log_path, "w", encoding="utf-8") as lf:
            lf.write("кадр\tэффект\tназвание\n")
            for fi, em in frame_log:
                nm = "без эффекта (сбой)" if em == 0 else EFFECT_NAMES.get(em, f"Эффект{em}")
                lf.write(f"{fi}\t{em}\t{nm}\n")
                usage[em] = usage.get(em, 0) + 1

    report_path = os.path.join(out_dir, f"{base_name}_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=== Минималистичный арт-генератор (ВИДЕО) ===\n")
        f.write(f"Исходный файл: {video_path}\n")
        f.write(f"Дата: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"Количество цветов: {'без ограничения' if n_colors is None else n_colors}\n")
        f.write(f"Масштаб: {scale}\n")
        f.write(f"Размытие: {blur_strength}\n")
        f.write(f"Тип: {format_effect_name(mode)} ({mode_tag})\n")
        f.write(f"Исходное разрешение: {orig_w}x{orig_h}\n")
        f.write(f"Итоговое разрешение: {new_w}x{new_h}\n")
        f.write(f"Общее количество кадров: {total_frames}\n")
        f.write(f"Итоговая длительность (обработка): {duration:.2f} сек\n")
        f.write(f"FPS исходное/обработки: {fps:.2f} / { (processed_count / duration) if duration>0 else 0.0 :.2f}\n\n")
        if _HAVE_PSUTIL:
            f.write(f"Пиковая память (RSS): {peak_mem / (1024*1024):.2f} MB\n")
        else:
            f.write("Пиковая память (RSS): psutil не установлен (N/A)\n")
        f.write(f"Итоговый файл: {out_path}\n")
        f.write(f"Итоговый размер файла: { _human_size(final_size) }\n")
        if bitrate_kbps is not None:
            f.write(f"Прибл. битрейт (H.264/CRF 18): {bitrate_kbps:.1f} kbit/s\n\n")
        else:
            f.write("Прибл. битрейт: N/A kbit/s\n\n")

        if usage:
            f.write("Использование эффектов по кадрам:\n")
            for em, cnt in sorted(usage.items(), key=lambda kv: -kv[1]):
                nm = "без эффекта (сбой)" if em == 0 else EFFECT_NAMES.get(em, f"Эффект{em}")
                f.write(f" {em:>2} {nm}: {cnt}\n")
            f.write("\n")

        if palette is not None:
            f.write("Палитра (RGB):\n")
            for color in palette:
                f.write(f" {tuple(int(c) for c in color)}\n")
        else:
            f.write("Палитра: не использовалась (без ограничения цветов)\n")

    print(f"\n{GREEN}Готово!{RESET}")
    print(f" Результат: {out_path}")
    if palette_path:
        print(f" Палитра: {palette_path}")
    if frames_log_path:
        print(f" Журнал эффектов по кадрам: {frames_log_path}")
    print(f" Отчёт: {report_path}")
