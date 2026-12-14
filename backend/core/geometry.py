"""Shared 2D polygon and bounding-box geometry algorithms (pure Python)."""
from __future__ import annotations

from typing import Sequence

Point2D = tuple[float, float]


def polygon_area(points: Sequence[Point2D]) -> float:
    """Compute unsigned polygon area using the shoelace formula."""
    n = len(points)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return abs(total) * 0.5


def bbox_area(b: Sequence[float]) -> float:
    return max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))


def bbox_intersection_area(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def bbox_of_polygon(points: Sequence[Point2D]) -> tuple[float, float, float, float]:
    if not points:
        return (0.0, 0.0, 0.0, 0.0)
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    return (min(xs), min(ys), max(xs), max(ys))


def _orient(a: Point2D, b: Point2D, c: Point2D) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_strictly_intersect(p1: Point2D, p2: Point2D, p3: Point2D, p4: Point2D, eps: float = 1e-6) -> bool:
    """Return True if two non-adjacent closed segments cross or improperly overlap."""
    if (
        max(p1[0], p2[0]) < min(p3[0], p4[0]) - eps
        or max(p3[0], p4[0]) < min(p1[0], p2[0]) - eps
        or max(p1[1], p2[1]) < min(p3[1], p4[1]) - eps
        or max(p3[1], p4[1]) < min(p1[1], p2[1]) - eps
    ):
        return False
    o1 = _orient(p1, p2, p3)
    o2 = _orient(p1, p2, p4)
    o3 = _orient(p3, p4, p1)
    o4 = _orient(p3, p4, p2)
    return (o1 * o2 < -eps) and (o3 * o4 < -eps)


def polygon_self_intersects(points: Sequence[Point2D]) -> bool:
    """Detect whether a polygon has any crossing non-adjacent edges (bowtie / figure-8)."""
    pts = list(points)
    if len(pts) >= 2 and pts[0] == pts[-1]:
        pts.pop()
    n = len(pts)
    if n < 4:
        return False
    for i in range(n):
        a1, a2 = pts[i], pts[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            b1, b2 = pts[j], pts[(j + 1) % n]
            if _segments_strictly_intersect(a1, a2, b1, b2):
                return True
    return False


def point_in_polygon(pt: Point2D, polygon: Sequence[Point2D], eps: float = 1e-6) -> bool:
    """Ray-casting point-in-polygon test (inclusive of boundary within eps)."""
    n = len(polygon)
    if n < 3:
        return False
    x, y = pt
    inside = False
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        # Boundary check
        dx, dy = x2 - x1, y2 - y1
        if abs((x - x1) * dy - (y - y1) * dx) <= eps * max(1.0, abs(dx) + abs(dy)):
            if min(x1, x2) - eps <= x <= max(x1, x2) + eps and min(y1, y2) - eps <= y <= max(y1, y2) + eps:
                return True
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


def polygon_contains_polygon(outer: Sequence[Point2D], inner: Sequence[Point2D]) -> bool:
    """Check whether a hole/inner polygon lies substantially inside an outer polygon."""
    if len(outer) < 3 or len(inner) < 3:
        return False
    # Check centroid + vertices (allow minor shared-boundary tolerance)
    cx = sum(p[0] for p in inner) / len(inner)
    cy = sum(p[1] for p in inner) / len(inner)
    if not point_in_polygon((cx, cy), outer):
        return False
    inside_cnt = sum(1 for p in inner if point_in_polygon(p, outer))
    return inside_cnt >= max(1, int(len(inner) * 0.75))
