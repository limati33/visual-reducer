# processor/effects/mode_53_oneline.py
"""
Единая линия: вся картинка нарисована ОДНОЙ непрерывной замкнутой линией,
которая обходит каждую клетку сетки ровно один раз (лабиринт на основе
случайного остовного дерева). Толщина линии зависит от яркости, но
ограничена шагом сетки, поэтому линия никогда не касается самой себя.
Цвет линии — цвет участка. Вход: RGB uint8.
"""
import cv2
import numpy as np


def _spanning_tree_cycle(nxc, nyc, rng):
    """Гамильтонов цикл по сетке (2*nxc) x (2*nyc) через остовное дерево
    на сетке nxc x nyc. Возвращает массив индексов клеток в порядке обхода."""
    nx = 2 * nxc

    def fid(x, y):
        return y * nx + x

    edges = set()

    def add(a, b):
        edges.add((a, b) if a < b else (b, a))

    def rem(a, b):
        edges.discard((a, b) if a < b else (b, a))

    for j in range(nyc):
        for i in range(nxc):
            A, B = fid(2 * i, 2 * j), fid(2 * i + 1, 2 * j)
            C, D = fid(2 * i + 1, 2 * j + 1), fid(2 * i, 2 * j + 1)
            add(A, B); add(B, C); add(C, D); add(D, A)

    # случайное остовное дерево (Краскал со случайными весами)
    cand = []
    for j in range(nyc):
        for i in range(nxc):
            if i + 1 < nxc:
                cand.append((rng.random(), i, j, 0))
            if j + 1 < nyc:
                cand.append((rng.random(), i, j, 1))
    cand.sort()
    parent = list(range(nxc * nyc))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for _, i, j, d in cand:
        a = j * nxc + i
        b = (j * nxc + i + 1) if d == 0 else ((j + 1) * nxc + i)
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        parent[ra] = rb
        if d == 0:      # соседи слева-справа
            B, C = fid(2 * i + 1, 2 * j), fid(2 * i + 1, 2 * j + 1)
            A2, D2 = fid(2 * i + 2, 2 * j), fid(2 * i + 2, 2 * j + 1)
            rem(B, C); rem(A2, D2); add(B, A2); add(C, D2)
        else:           # соседи сверху-снизу
            C, D = fid(2 * i + 1, 2 * j + 1), fid(2 * i, 2 * j + 1)
            A2, B2 = fid(2 * i, 2 * j + 2), fid(2 * i + 1, 2 * j + 2)
            rem(C, D); rem(A2, B2); add(D, A2); add(C, B2)

    n = nx * 2 * nyc
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)

    order = np.empty(n, np.int64)
    prev, cur = -1, 0
    for k in range(n):
        order[k] = cur
        nxt = adj[cur][0] if adj[cur][0] != prev else adj[cur][1]
        prev, cur = cur, nxt
    return order


def _chaikin_closed(p, iters):
    for _ in range(iters):
        nxt = np.roll(p, -1, axis=0)
        q = 0.75 * p + 0.25 * nxt
        r = 0.25 * p + 0.75 * nxt
        out = np.empty((len(p) * 2, p.shape[1]), p.dtype)
        out[0::2], out[1::2] = q, r
        p = out
    return p


def apply_oneline(img, w=None, h=None, out_dir=None, base_name=None,
                  spacing=6.0,        # шаг линии (px при ~768) — меньше = детальнее
                  min_thick=0.10,     # толщина в тёмном месте (доля шага)
                  max_thick=0.74,     # в светлом; <0.8 гарантирует «без касаний»
                  gamma=0.85,
                  smooth_iters=2,     # сглаживание изгибов
                  background=0.05,
                  supersample=2):
    if img is None:
        return None
    img = np.ascontiguousarray(img)
    H, W = img.shape[:2]
    S = max(H, W) / 768.0
    s = max(3.0, spacing * S)

    nxc, nyc = int(W // s) // 2, int(H // s) // 2
    if nxc < 2 or nyc < 2:
        return img
    nx, ny = 2 * nxc, 2 * nyc
    ox, oy = (W - nx * s) / 2.0, (H - ny * s) / 2.0

    rng = np.random.default_rng(53)
    order = _spanning_tree_cycle(nxc, nyc, rng)
    fx, fy = order % nx, order // nx
    x = ox + (fx + 0.5) * s
    y = oy + (fy + 0.5) * s

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray = cv2.GaussianBlur(gray, (0, 0), 0.45 * s)
    xi = np.clip(x, 0, W - 1).astype(np.int32)
    yi = np.clip(y, 0, H - 1).astype(np.int32)
    lo, hi = np.percentile(gray[::5, ::5], (3, 97))
    lum = np.clip((gray[yi, xi] - lo) / max(hi - lo, 0.05), 0, 1) ** gamma
    t = (min_thick + (max_thick - min_thick) * lum) * s          # толщина в px
    col = img[yi, xi].astype(np.float32)

    data = np.column_stack([x, y, t, col]).astype(np.float32)
    data = _chaikin_closed(data, smooth_iters)
    X, Y, T, C = data[:, 0], data[:, 1], data[:, 2], data[:, 3:]

    colors, counts = np.unique(img.reshape(-1, 3), axis=0, return_counts=True)
    bg = (colors[np.argmax(counts)].astype(np.float32) * background).astype(np.uint8)
    ss = max(1, int(supersample))
    canvas = np.empty((H * ss, W * ss, 3), np.uint8)
    canvas[:] = bg

    sh = 3
    f = 1 << sh
    k = ss * f
    Xs = np.round(X * k).astype(np.int32)
    Ys = np.round(Y * k).astype(np.int32)
    Rs = np.maximum(1, np.round(T * 0.5 * k)).astype(np.int32)
    Cs = np.clip(C, 0, 255).astype(np.uint8)
    for i in range(len(Xs)):
        c = Cs[i]
        cv2.circle(canvas, (int(Xs[i]), int(Ys[i])), int(Rs[i]),
                   (int(c[0]), int(c[1]), int(c[2])), -1, cv2.LINE_AA, sh)

    if ss > 1:
        canvas = cv2.resize(canvas, (W, H), interpolation=cv2.INTER_AREA)
    return canvas
