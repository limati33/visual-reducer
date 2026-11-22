# processor/effects/mode_50_refraction.py
import cv2
import numpy as np

def apply_refraction(img, w=None, h=None, out_dir=None, base_name=None,
                        num_points=900, border_thickness=2, palette=None, **kwargs):
    h_img, w_img = img.shape[:2]

    # 1. Генерация точек: адаптивное распределение по краям + случайные точки
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edge_pts = np.column_stack(np.where(edges > 0))

    points = []
    if len(edge_pts) > 0:
        idx = np.random.choice(len(edge_pts), size=min(num_points // 2, len(edge_pts)), replace=False)
        points.extend([(int(edge_pts[i][1]), int(edge_pts[i][0])) for i in idx])

    rand_cnt = num_points - len(points)
    rand_x = np.random.randint(0, w_img, rand_cnt)
    rand_y = np.random.randint(0, h_img, rand_cnt)
    points.extend(zip(rand_x, rand_y))

    # Корнер-поинты для полного перекрытия
    points.extend([(0, 0), (w_img - 1, 0), (0, h_img - 1), (w_img - 1, h_img - 1)])

    # 2. Построение диаграммы Вороного
    rect = (0, 0, w_img, h_img)
    subdiv = cv2.Subdiv2D(rect)
    for p in points:
        px = max(0, min(w_img - 1, p[0]))
        py = max(0, min(h_img - 1, p[1]))
        subdiv.insert((float(px), float(py)))

    facets, _ = subdiv.getVoronoiFacetList([])

    out = np.zeros_like(img)

    # 3. Отрисовка ячеек со средним цветом области
    for facet in facets:
        poly = np.array(facet, dtype=np.int32)
        mask = np.zeros((h_img, w_img), dtype=np.uint8)
        cv2.fillConvexPoly(mask, poly, 255)

        mean_color = cv2.mean(img, mask=mask)[:3]
        color = np.array(mean_color, dtype=np.uint8)

        if palette is not None and len(palette) > 0:
            dists = np.linalg.norm(palette - color, axis=1)
            color = palette[np.argmin(dists)]

        cv2.fillPoly(out, [poly], color.tolist())
        if border_thickness > 0:
            cv2.polylines(out, [poly], True, (25, 25, 25), border_thickness, cv2.LINE_AA)

    return out