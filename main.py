import os
import sys
import time
from utils.logging_utils import log_error
from utils.file_utils import resolve_shortcut
from utils.input_utils import ask_int, ask_float, parse_int_list, parse_mode_list, parse_frame_schedules
from utils.ui_utils import select_images_via_dialog
from utils.effects_table import show_effects_table
from processor.single_image import process_single
from processor.video import process_video
from processor.effects import EFFECTS
from colorama import Fore, Style

# Цвета
RESET = Style.RESET_ALL
BOLD = Style.BRIGHT
CYAN = Fore.CYAN
GREEN = Fore.GREEN
YELLOW = Fore.YELLOW
RED = Fore.RED
MAGENTA = Fore.MAGENTA
BLUE = Fore.BLUE

VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv', '.wmv'}


def collect_input_paths(args):
    input_paths = []
    temp_parts = []

    for a in args:
        part = str(a).strip('"').strip("'").strip()
        if not part:
            continue

        # Добавляем кусок пути в буфер
        temp_parts.append(part)
        # Пытаемся склеить всё, что накопилось в буфере, через пробел
        joined_path = " ".join(temp_parts)
        
        resolved = resolve_shortcut(joined_path)
        
        if os.path.isfile(resolved):
            # Если склеенный путь оказался реальным файлом — берём его!
            input_paths.append(resolved)
            temp_parts = []  # Очищаем буфер для следующего файла
            
    # Если цикл закончился, а в буфере что-то осталось (путь так и не собрался)
    if temp_parts:
        failed_path = " ".join(temp_parts)
        print(f"{YELLOW}Внимание: '{failed_path}' → не найден или не файл — пропущен.{RESET}")

    return input_paths


def get_input_paths():
    # 1) Сначала пробуем аргументы командной строки
    args = [a.strip('"').strip("'") for a in sys.argv[1:]]
    input_paths = collect_input_paths(args)

    if input_paths:
        return input_paths

    # 2) Если аргументов нет — открываем диалог выбора
    try:
        selected = select_images_via_dialog()
    except Exception as e:
        print(f"{RED}Не удалось открыть диалог выбора файлов: {e}{RESET}")
        return []

    if not selected:
        return []

    if isinstance(selected, str):
        selected = [selected]

    for p in selected:
        resolved = resolve_shortcut(p)
        if os.path.isfile(resolved):
            input_paths.append(resolved)
        else:
            print(f"{YELLOW}Внимание: '{p}' → не найден или не файл — пропущен.{RESET}")

    return input_paths


def is_video(path):
    _, ext = os.path.splitext(path)
    return ext.lower() in VIDEO_EXTENSIONS


def main():
    print(f"\n{BOLD}{BLUE}МИНИМАЛИСТИЧНЫЙ АРТ-ГЕНЕРАТОР (ФОТО + ВИДЕО){RESET}")
    print(f"{MAGENTA}{'=' * 40}{RESET}")
    show_effects_table()

    input_paths = get_input_paths()

    if not input_paths:
        print(f"{RED}Файлы не выбраны. Выход.{RESET}")
        return

    print(f"{CYAN}Выбрано:{RESET} {len(input_paths)} файл(ов)")
    for i, p in enumerate(input_paths, 1):
        print(f"  {i}. {os.path.basename(p)}")

    # --- Режим видео (спрашиваем только если среди файлов есть видео) ---
    has_video = any(is_video(p) for p in input_paths)
    has_photo = any(not is_video(p) for p in input_paths)
    frame_mode = False
    if has_video:
        print(f"\n{BOLD}{CYAN}Режим обработки видео:{RESET}")
        print(f"  {BOLD}1{RESET} — обычный: один эффект на всё видео")
        print(f"  {BOLD}2{RESET} — новый: эффект меняется от кадра к кадру "
              f"(как будто каждый кадр рисует свой художник)")
        while True:
            vm = input(f"{YELLOW}Режим видео [1/2, Enter = 1]: {RESET}").strip()
            if vm in ("", "1", "2"):
                frame_mode = (vm == "2")
                break
            print(f"{RED}Введите 1 или 2.{RESET}")

    # --- Ввод параметров ---
    ncolors_input = input(f"{YELLOW}Количество цветов (2–512 или 'all' или 'no limit'): {RESET}").strip()
    n_colors_list = parse_int_list(ncolors_input, 2, 512)

    if n_colors_list is None:
        print("Режим: без ограничения количества цветов")
        n_colors_iter = [None]
        n_colors_count = 1
    elif not n_colors_list:
        return
    else:
        print("Будут использованы цвета:", n_colors_list)
        n_colors_iter = n_colors_list
        n_colors_count = len(n_colors_list)

    scale = ask_float("Масштаб (1 = оригинал, 0.1–2.0): ", 0.1, 2.0)

    blur_input = input(f"{YELLOW}Размытие (0–5) [Видео использует 1 значение]: {RESET}").strip()
    blur_list = parse_int_list(blur_input, 0, 5)
    if not blur_list:
        return

    max_mode = max(EFFECTS.keys())

    def _valid(m):
        return all(x in EFFECTS for x in (m if isinstance(m, (list, tuple)) else [m]))

    # Эффекты для фото и для видео в обычном режиме
    modes_list = []
    if has_photo or (has_video and not frame_mode):
        modes_input = input(f"{YELLOW}Тип эффекта (1–{max_mode} или 'all', можно комбинации '9+12'): {RESET}").strip()
        modes_list = parse_mode_list(modes_input, 1, max_mode)
        # в нумерации эффектов могут быть пропуски — выкидываем несуществующие
        modes_list = [m for m in modes_list if _valid(m)]
        if not modes_list:
            print(f"{RED}Нет подходящих эффектов.{RESET}")
            return

    # Эффекты по кадрам (новый видеорежим)
    schedules = []
    if has_video and frame_mode:
        print(f"\n{BOLD}{CYAN}Эффекты по кадрам{RESET} (номера 1–{max_mode}):")
        print("  5          — один эффект на все кадры")
        print("  5+12+30    — эффекты чередуются: кадр 1 → 5, кадр 2 → 12, кадр 3 → 30, дальше по кругу")
        print("  r          — каждый кадр случайный эффект")
        print("  r+r+r      — тоже случайный на каждом кадре (r всегда выбирается заново)")
        print("  5+r+12     — смесь: фиксированные и случайные по очереди")
        print("  3-6        — диапазон (как 3+4+5+6)")
        print("  a,b        — через запятую: несколько вариантов, каждый — отдельное видео")
        sched_input = input(f"{YELLOW}Эффекты по кадрам: {RESET}").strip()
        schedules = parse_frame_schedules(sched_input, EFFECTS.keys())
        if not schedules:
            print(f"{RED}Нет подходящих вариантов.{RESET}")
            return
        # один фиксированный эффект = обычный режим
        schedules = [s.fixed_effect if s.is_single_fixed else s for s in schedules]

    video_modes = schedules if frame_mode else modes_list

    # --- Запуск обработки ---
    start_time = time.time()

    for idx_path, path in enumerate(input_paths, 1):
        print(f"\n{BOLD}{BLUE}>>> Файл {idx_path}/{len(input_paths)}: {os.path.basename(path)}{RESET}")

        if is_video(path):
            total_v_tasks = n_colors_count * len(blur_list) * len(video_modes)
            current_v_task = 0

            print(f"{MAGENTA}Режим ВИДЕО: Запланировано {total_v_tasks} вариант(а/ов).{RESET}")
            print(f"{YELLOW}ВНИМАНИЕ: Обработка видео долгая. Наберитесь терпения.{RESET}")

            for n_colors in n_colors_iter:
                for blur_strength in blur_list:
                    for mode in video_modes:
                        current_v_task += 1
                        print(f"\n{BOLD}{CYAN}>>> Видео-вариант {current_v_task}/{total_v_tasks}{RESET}")
                        print(f"Параметры: Цветов={n_colors}, Размытие={blur_strength}, Эффект={mode}")

                        try:
                            process_video(path, n_colors, scale, blur_strength, mode)
                        except Exception as e:
                            print(f"{RED}Ошибка видео: {e}{RESET}")
                            log_error("Ошибка видео", e, path, n_colors, blur_strength, mode)
        else:
            local_tasks = n_colors_count * len(blur_list) * len(modes_list)
            completed_local = 0

            for n_colors in n_colors_iter:
                for blur_strength in blur_list:
                    for mode in modes_list:
                        completed_local += 1
                        print(f"\n{MAGENTA}> Фото-арт {completed_local}/{local_tasks}: C={n_colors} B={blur_strength} M={mode}{RESET}")
                        try:
                            process_single(path, n_colors, scale, blur_strength, mode)
                        except Exception as e:
                            print(f"{RED}[Ошибка] {e}{RESET}")
                            log_error("Ошибка фото", e, path, n_colors, blur_strength, mode)

    total_time = time.time() - start_time
    mins, secs = divmod(int(total_time), 60)
    print(f"\n\n{GREEN}ВСЕ ЗАДАЧИ ВЫПОЛНЕНЫ!{RESET} ({mins} мин {secs} сек)")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n{RED}Критическая ошибка при запуске:{RESET}\n{e}")
        import traceback
        traceback.print_exc()
    finally:
        print(f"\n{MAGENTA}{'=' * 40}{RESET}")
        input(f"{YELLOW}Нажмите Enter, чтобы выйти...{RESET}")
