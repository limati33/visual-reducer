# processor/frame_schedule.py
"""
Расписание эффектов по кадрам для нового видеорежима
(«каждый кадр — свой художник»).

Расписание — это циклический список «слотов». Слот — номер эффекта (int)
либо None, что означает «случайный эффект». Кадр i берёт слот i % len(slots);
если слот случайный, эффект выбирается заново КАЖДЫЙ раз, когда слот
доходит до очереди.

Примеры (как их вводит пользователь):
    "5"          -> все кадры эффектом 5 (обычный режим)
    "5+12+30"    -> кадры по очереди: 5, 12, 30, 5, 12, 30, ...
    "r"          -> каждый кадр случайный эффект
    "r+r+r"      -> то же самое: каждый слот случайный (длина цикла 3)
    "5+r+12"     -> 5, случайный, 12, 5, новый случайный, 12, ...
"""
import random


class FrameSchedule:
    def __init__(self, slots, pool, seed=None, avoid_repeat=True):
        if not slots:
            raise ValueError("Пустое расписание эффектов")
        self.slots = list(slots)                 # int или None
        self.pool = sorted(set(pool))            # из чего выбирать случайные
        self.avoid_repeat = avoid_repeat         # не ставить один и тот же эффект подряд
        self._seed = seed
        self.rng = random.Random(seed)
        self.last = None

    # --- состояние ---
    def reset(self):
        """Вызывается в начале каждого видео."""
        self.rng = random.Random(self._seed)
        self.last = None

    def pick(self, frame_idx):
        """Номер эффекта для кадра frame_idx."""
        slot = self.slots[frame_idx % len(self.slots)]
        if slot is None:
            cands = self.pool
            if self.avoid_repeat and len(cands) > 1 and self.last in cands:
                cands = [c for c in cands if c != self.last]
            effect = self.rng.choice(cands)
        else:
            effect = slot
        self.last = effect
        return effect

    # --- описание ---
    @property
    def is_single_fixed(self):
        return len(self.slots) == 1 and self.slots[0] is not None

    @property
    def fixed_effect(self):
        return self.slots[0]

    @property
    def uses_random(self):
        return any(s is None for s in self.slots)

    def tag(self):
        """Метка для имени папки."""
        # Метка идёт в имя папки; на Windows путь > 260 символов ломает
        # OpenCV/FFmpeg, поэтому длинные расписания сокращаем.
        sl = self.slots
        full = "alt-" + "+".join("r" if s is None else str(s) for s in sl)
        if len(full) <= 28:
            return full
        if all(s is not None for s in sl) and len(sl) > 2 and \
                all(b - a == 1 for a, b in zip(sl, sl[1:])):
            return f"alt-{sl[0]}to{sl[-1]}"
        import zlib
        h = zlib.crc32(full.encode()) & 0xFFFF
        return f"alt-{len(sl)}fx-{h:04x}"

    def describe(self, names=None):
        names = names or {}
        parts = ["случайный" if s is None else names.get(s, f"Эффект{s}") for s in self.slots]
        return " → ".join(parts) + " (по кругу)"

    def __repr__(self):
        return f"FrameSchedule({self.tag()})"
