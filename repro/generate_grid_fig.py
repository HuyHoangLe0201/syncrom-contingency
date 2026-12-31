"""Generate standalone TikZ source fig2_grid.tex directly from ANDES IEEE 39-bus topology.

Panel (a): Authentic orthogonal IEEE 39-bus single-line diagram (39 busbars, 34 lines,
12 transformers, 10 GENROU AC sources with terminal PMU markers, 19 filled triangular
PQ load arrows, and 4 held-out tripped lines) with strict geometric verification.
Panel (b): Physical equivalent network Y_bus -> Schur complement -> internal graph Y_red.
"""
from __future__ import annotations

import math
from pathlib import Path
import andes

BusDef = tuple[float, float, str, float]  # (cx, cy, orient 'H'|'V', half_len)
Pt = tuple[float, float]


def seg_endpoints_of_bus(bus: BusDef) -> tuple[Pt, Pt]:
    cx, cy, ori, hl = bus
    if ori == "H":
        return (cx - hl, cy), (cx + hl, cy)
    return (cx, cy - hl), (cx, cy + hl)


def dist_pt_seg(p: Pt, a: Pt, b: Pt) -> float:
    px, py = p
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def segs_intersect_strict_or_overlap(a1: Pt, a2: Pt, b1: Pt, b2: Pt, share_endpoint: bool = False) -> bool:
    """Return True if two orthogonal segments cross, touch (unless allowed shared endpoint), or overlap."""
    eps = 1e-6
    ah = abs(a1[1] - a2[1]) < eps
    bh = abs(b1[1] - b2[1]) < eps
    ax1, ax2 = min(a1[0], a2[0]), max(a1[0], a2[0])
    ay1, ay2 = min(a1[1], a2[1]), max(a1[1], a2[1])
    bx1, bx2 = min(b1[0], b2[0]), max(b1[0], b2[0])
    by1, by2 = min(b1[1], b2[1]), max(b1[1], b2[1])

    if ah and bh:
        if abs(a1[1] - b1[1]) > eps:
            return False
        lo, hi = max(ax1, bx1), min(ax2, bx2)
        return hi - lo > (eps if share_endpoint else -eps)
    if (not ah) and (not bh):
        if abs(a1[0] - b1[0]) > eps:
            return False
        lo, hi = max(ay1, by1), min(ay2, by2)
        return hi - lo > (eps if share_endpoint else -eps)
    # One H, one V
    hx1, hx2, hy = (ax1, ax2, a1[1]) if ah else (bx1, bx2, b1[1])
    vx, vy1, vy2 = (b1[0], by1, by2) if ah else (a1[0], ay1, ay2)
    if share_endpoint:
        # Allowed to meet strictly at endpoint
        in_x = hx1 - eps <= vx <= hx2 + eps
        in_y = vy1 - eps <= hy <= vy2 + eps
        if not (in_x and in_y):
            return False
        # Strict interior crossing?
        if (hx1 + eps < vx < hx2 - eps) and (vy1 + eps < hy < vy2 - eps):
            return True
        return False
    return (hx1 - eps <= vx <= hx2 + eps) and (vy1 - eps <= hy <= vy2 + eps)


def verify_orthogonal_layout(
    buses: dict[int, BusDef],
    routes: dict[tuple[int, int], list[Pt]],
    andes_edges: list[tuple[int, int, int]],
    gen_circles: dict[int, tuple[float, float, float]],
    pq_arrows: dict[int, tuple[Pt, Pt]],
    marker_specs: dict[tuple[int, int], tuple[int, float, str]],
) -> None:
    eps = 1e-5
    assert set(buses.keys()) == set(range(1, 40)), "Must contain buses 1..39"
    andes_pairs = {(min(a, b), max(a, b)): t for a, b, t in andes_edges}
    assert set(routes.keys()) == set(andes_pairs.keys()), (
        f"Route mismatch: missing={set(andes_pairs)-set(routes)}, extra={set(routes)-set(andes_pairs)}"
    )

    all_segs: list[tuple[tuple[int, int], int, Pt, Pt]] = []
    # Collect all marker margin issues in one pass
    marker_issues = []
    # Check orthogonality, endpoints on busbars, and markers
    for pair, pts in routes.items():
        b1, b2 = pair
        assert len(pts) >= 2, f"Route {pair} needs >=2 points"
        # First point on bus b1, last on bus b2
        ba1, ba2 = seg_endpoints_of_bus(buses[b1])
        bb1, bb2 = seg_endpoints_of_bus(buses[b2])
        if dist_pt_seg(pts[0], ba1, ba2) >= 1e-3:
            marker_issues.append(f"Route {pair} start {pts[0]} not on bus {b1}")
        if dist_pt_seg(pts[-1], bb1, bb2) >= 1e-3:
            marker_issues.append(f"Route {pair} end {pts[-1]} not on bus {b2}")
        # Every segment strictly H or V and nonzero length
        for i in range(len(pts) - 1):
            p, q = pts[i], pts[i + 1]
            dx, dy = abs(p[0] - q[0]), abs(p[1] - q[1])
            assert dx < eps or dy < eps, f"Non-orthogonal segment in {pair}: {p} -> {q}"
            assert dx > 0.1 or dy > 0.1, f"Zero/tiny segment in {pair}: {p} -> {q}"
            all_segs.append((pair, i, p, q))

        # Check marker margin if transformer or tripped line
        if pair in marker_specs:
            sidx, frac, mtype = marker_specs[pair]
            p, q = pts[sidx], pts[sidx + 1]
            L = math.hypot(q[0] - p[0], q[1] - p[1])
            mx = p[0] + frac * (q[0] - p[0])
            my = p[1] + frac * (q[1] - p[1])
            d_end = min(math.hypot(mx - p[0], my - p[1]), math.hypot(mx - q[0], my - q[1]))
            if d_end < 2.2 - 1e-3:
                marker_issues.append(
                    f"{mtype} marker on {pair} seg {sidx} (L={L:.2f}) too close to corner/bus: {d_end:.2f} mm"
                )

    # Check crossings and parallel overlaps across all branch segments
    issues = []
    for i in range(len(all_segs)):
        p1, s1, a1, a2 = all_segs[i]
        for j in range(i + 1, len(all_segs)):
            p2, s2, b1, b2 = all_segs[j]
            if p1 == p2:
                # Consecutive segments share a corner; non-consecutive must not touch
                if abs(s1 - s2) == 1:
                    if segs_intersect_strict_or_overlap(a1, a2, b1, b2, share_endpoint=True):
                        issues.append(f"Self-overlap {p1} segs {s1},{s2}")
                else:
                    if segs_intersect_strict_or_overlap(a1, a2, b1, b2, share_endpoint=False):
                        issues.append(f"Self-crossing {p1} segs {s1},{s2}")
            else:
                # Two distinct routes may legitimately attach to the same point on a shared busbar
                shared_buses = set(p1) & set(p2)
                allowed_shared_pt = False
                if shared_buses:
                    is_p1_end = (s1 == 0 or s1 == len(routes[p1]) - 2)
                    is_p2_end = (s2 == 0 or s2 == len(routes[p2]) - 2)
                    if is_p1_end and is_p2_end:
                        for sb in shared_buses:
                            ba, bb = seg_endpoints_of_bus(buses[sb])
                            for ep1 in (a1, a2):
                                for ep2 in (b1, b2):
                                    if math.hypot(ep1[0] - ep2[0], ep1[1] - ep2[1]) < 1e-4 and dist_pt_seg(ep1, ba, bb) < 1e-3:
                                        if not segs_intersect_strict_or_overlap(a1, a2, b1, b2, share_endpoint=True):
                                            allowed_shared_pt = True
                if not allowed_shared_pt and segs_intersect_strict_or_overlap(a1, a2, b1, b2, share_endpoint=False):
                    issues.append(f"Crossing/overlap {p1}[{s1}] {a1}->{a2} vs {p2}[{s2}] {b1}->{b2}")

    # Check non-incident segment vs busbar clearance
    bus_clear_issues = []
    min_bus_clear = 999.0
    for b, bdef in buses.items():
        ba, bb = seg_endpoints_of_bus(bdef)
        for pair, sidx, p, q in all_segs:
            if b in pair:
                continue
            d = min(
                dist_pt_seg(ba, p, q),
                dist_pt_seg(bb, p, q),
                dist_pt_seg(p, ba, bb),
                dist_pt_seg(q, ba, bb),
            )
            if d < min_bus_clear:
                min_bus_clear = d
            if d < 1.0:
                bus_clear_issues.append(f"Seg {pair}[{sidx}] too close ({d:.2f} mm) to bus {b}")

    # Check non-incident segment vs generator circle clearance
    gen_clear_issues = []
    for gb, (gx, gy, gr) in gen_circles.items():
        for pair, sidx, p, q in all_segs:
            if gb in pair:
                continue
            d = dist_pt_seg((gx, gy), p, q) - gr
            if d < 1.0:
                gen_clear_issues.append(f"Seg {pair}[{sidx}] too close ({d:.2f} mm) to G-circle bus {gb}")

    # Check PQ arrow orthogonality and no crossing with branch segments
    pq_issues = []
    for b, (p0, p1) in pq_arrows.items():
        dx, dy = abs(p0[0] - p1[0]), abs(p0[1] - p1[1])
        assert dx < eps or dy < eps, f"PQ arrow bus {b} not orthogonal: {p0}->{p1}"
        for pair, sidx, a, c in all_segs:
            if b in pair and dist_pt_seg(p0, a, c) < eps:
                continue
            if segs_intersect_strict_or_overlap(p0, p1, a, c, share_endpoint=False):
                pq_issues.append(f"PQ bus {b} intersects {pair}[{sidx}]")

    all_errors = []
    if marker_issues:
        all_errors.append("Marker/endpoint issues:\n  " + "\n  ".join(marker_issues))
    if issues:
        all_errors.append("Routing crossings/overlaps:\n  " + "\n  ".join(issues))
    if bus_clear_issues:
        all_errors.append("Busbar clearance violations:\n  " + "\n  ".join(bus_clear_issues))
    if gen_clear_issues:
        all_errors.append("Generator circle clearance violations:\n  " + "\n  ".join(gen_clear_issues))
    if pq_issues:
        all_errors.append("PQ arrow collisions:\n  " + "\n  ".join(pq_issues))
    assert not all_errors, "\n".join(all_errors)

    # Check parallel route-to-route spacing (informational)
    print(f"Verified IEEE 39 orthogonal layout: 39 busbars, {len(routes)} branches, 0 crossings")
    print(f"  min non-incident busbar clearance: {min_bus_clear:.2f} mm")


def main() -> None:
    ss = andes.load(andes.get_case("ieee39/ieee39_full.xlsx"), setup=False, no_output=True)
    edges = [(int(b1), int(b2), int(t)) for b1, b2, t in zip(ss.Line.bus1.v, ss.Line.bus2.v, ss.Line.trans.v)]
    gen_buses = {int(b): f"G{i+1}" for i, b in enumerate(ss.GENROU.bus.v)}
    pq_buses = sorted(int(b) for b in ss.PQ.bus.v)
    tripped = {(1, 2), (3, 4), (6, 7), (14, 15)}

    # ======================================================================
    # PANEL (a) BUSBARS: (cx, cy, 'H'|'V', half_len) inside [4..109] x [9..84]
    # ======================================================================
    buses: dict[int, BusDef] = {
        # West / NY corridor
        39: (14.5, 16.5, "V", 3.6),   # G10 (slack), PQ
        1:  (14.5, 57.5, "H", 2.8),
        9:  (24.0, 16.5, "V", 2.8),
        8:  (30.5, 23.0, "H", 3.8),   # PQ
        7:  (38.0, 16.5, "V", 2.8),   # PQ
        5:  (30.5, 36.5, "H", 3.6),
        6:  (40.5, 29.0, "H", 4.6),   # deg 4 hub
        31: (44.0, 16.5, "H", 2.4),   # G2, PQ

        # Northwest & North corridor
        2:  (24.0, 68.0, "H", 4.8),   # deg 4 hub
        30: (24.0, 77.2, "H", 2.2),   # G1
        25: (43.5, 70.5, "H", 4.2),   # PQ
        37: (43.5, 79.2, "H", 2.2),   # G8
        26: (62.5, 70.5, "H", 4.8),   # PQ, deg 4 hub
        28: (76.0, 78.5, "V", 2.8),   # PQ
        29: (88.0, 71.5, "H", 4.2),   # PQ
        38: (99.0, 71.5, "V", 2.2),   # G9
        27: (62.5, 59.5, "H", 2.8),   # PQ

        # Central spine
        3:  (32.5, 57.5, "H", 4.2),   # PQ
        18: (47.0, 57.5, "V", 2.8),   # PQ
        17: (62.5, 50.0, "H", 4.0),
        4:  (32.5, 45.5, "H", 3.8),   # PQ
        14: (53.5, 45.5, "H", 4.0),
        15: (64.5, 39.5, "H", 3.2),   # PQ

        # South-central loop
        11: (50.0, 29.0, "V", 3.6),
        12: (56.0, 36.0, "H", 3.2),   # PQ (between two T)
        13: (62.0, 29.0, "V", 3.6),
        10: (56.0, 22.0, "H", 3.6),
        32: (56.0, 12.8, "H", 2.2),   # G3

        # Eastern hub & generator wings
        16: (75.5, 44.5, "V", 5.8),   # PQ, deg 5 hub
        19: (82.0, 58.0, "V", 4.4),
        33: (92.5, 60.5, "V", 2.2),   # G4
        20: (91.5, 49.0, "H", 3.2),   # PQ
        34: (101.2, 49.0, "V", 2.2),  # G5
        21: (84.0, 35.5, "V", 2.8),   # PQ
        22: (90.5, 27.5, "H", 3.6),
        35: (101.2, 27.5, "V", 2.2),  # G6
        23: (85.0, 17.5, "H", 4.2),   # PQ
        36: (96.0, 12.5, "V", 2.2),   # G7
        24: (75.5, 24.5, "V", 2.8),   # PQ
    }

    # ======================================================================
    # EXACT 46 ORTHOGONAL ROUTES keyed by (min(b1,b2), max(b1,b2))
    # Every route leaves its endpoint busbar perpendicularly!
    # ======================================================================
    routes: dict[tuple[int, int], list[Pt]] = {
        # West / NY corridor
        (1, 39):  [(14.5, 57.5), (14.5, 20.1)],  # -> waits, (14.5,20.1) is top of V bus 39? Let's tap left/top cleanly!
        (1, 2):   [(14.5, 57.5), (14.5, 68.0), (19.2, 68.0)],  # Bus 2 left end
        (9, 39):  [(24.0, 16.5), (14.5, 16.5)],
        (8, 9):   [(28.0, 23.0), (28.0, 16.5), (24.0, 16.5)],
        (7, 8):   [(38.0, 16.5), (33.0, 16.5), (33.0, 23.0)],
        (5, 8):   [(30.5, 36.5), (30.5, 23.0)],
        (4, 5):   [(30.5, 45.5), (30.5, 36.5)],
        (5, 6):   [(33.0, 36.5), (38.0, 36.5), (38.0, 29.0)],
        (6, 7):   [(38.0, 29.0), (38.0, 16.5)],
        (6, 31):  [(44.0, 29.0), (44.0, 16.5)],
        (6, 11):  [(45.1, 29.0), (50.0, 29.0)],

        # Northwest & North corridor
        (2, 30):  [(24.0, 68.0), (24.0, 77.2)],
        (2, 3):   [(26.8, 68.0), (26.8, 61.5), (30.5, 61.5), (30.5, 57.5)],
        (2, 25):  [(28.8, 68.0), (28.8, 70.5), (39.3, 70.5)],
        (25, 37): [(43.5, 70.5), (43.5, 79.2)],
        (25, 26): [(47.7, 70.5), (57.7, 70.5)],
        (26, 27): [(62.5, 70.5), (62.5, 59.5)],
        (26, 28): [(65.5, 70.5), (65.5, 78.5), (76.0, 78.5)],
        (26, 29): [(67.3, 70.5), (88.0, 70.5), (88.0, 71.5)],
        (28, 29): [(76.0, 78.5), (86.0, 78.5), (86.0, 71.5)],
        (29, 38): [(92.2, 71.5), (99.0, 71.5)],
        (17, 27): [(62.5, 50.0), (62.5, 59.5)],

        # Central spine
        (3, 4):   [(32.5, 57.5), (32.5, 45.5)],
        (3, 18):  [(36.7, 57.5), (47.0, 57.5)],
        (17, 18): [(60.0, 50.0), (60.0, 57.5), (47.0, 57.5)],
        (4, 14):  [(36.3, 45.5), (49.5, 45.5)],
        (14, 15): [(57.5, 45.5), (64.5, 45.5), (64.5, 39.5)],
        (15, 16): [(67.7, 39.5), (72.5, 39.5), (72.5, 41.0), (75.5, 41.0)],
        (16, 17): [(75.5, 48.0), (66.5, 48.0), (66.5, 50.0)],

        # South-central loop
        (10, 11): [(53.5, 22.0), (50.0, 22.0), (50.0, 26.5)],
        (10, 13): [(58.5, 22.0), (62.0, 22.0), (62.0, 26.5)],
        (10, 32): [(56.0, 22.0), (56.0, 12.8)],
        (11, 12): [(50.0, 31.5), (50.0, 36.0), (52.8, 36.0)],
        (12, 13): [(59.2, 36.0), (62.0, 36.0), (62.0, 31.5)],
        (13, 14): [(62.0, 29.0), (65.8, 29.0), (65.8, 33.8), (55.0, 33.8)],  # FIX below!
    }

    # Rebuild routes cleanly with exact perpendicular alignment & zero awkward bends!
    # Adjusting a few busbars slightly makes every route super clean 1- or 2-segment Manhattan!
    buses = {
        # West / NY corridor
        39: (14.5, 16.5, "H", 3.4),   # G10 (left/down), PQ (left)
        1:  (14.5, 56.5, "H", 2.8),
        9:  (24.0, 16.5, "V", 2.6),
        8:  (30.5, 23.0, "H", 3.8),   # PQ
        7:  (38.0, 16.5, "V", 2.6),   # PQ
        5:  (30.5, 36.0, "H", 3.6),
        6:  (40.5, 29.0, "H", 4.6),   # deg 4
        31: (44.0, 16.5, "H", 2.4),   # G2, PQ

        # Northwest & North corridor
        2:  (24.5, 68.0, "H", 4.8),   # deg 4
        30: (24.5, 76.0, "H", 2.2),   # G1
        25: (43.5, 70.5, "H", 4.0),   # PQ
        37: (43.5, 77.6, "H", 2.2),   # G8
        26: (62.5, 70.5, "H", 4.8),   # PQ, deg 4
        28: (76.0, 79.0, "H", 3.0),   # PQ
        29: (88.0, 70.5, "H", 4.0),   # PQ
        38: (99.0, 70.5, "V", 2.2),   # G9
        27: (62.5, 59.5, "H", 2.8),   # PQ

        # Central spine
        3:  (32.5, 57.5, "H", 4.2),   # PQ
        18: (47.5, 57.5, "V", 2.8),   # PQ
        17: (62.5, 49.5, "H", 4.0),
        4:  (32.5, 45.0, "H", 3.8),   # PQ
        14: (53.5, 45.0, "H", 4.0),
        15: (65.0, 39.5, "H", 3.2),   # PQ

        # South-central loop
        11: (50.0, 29.0, "H", 3.0),
        12: (56.0, 37.5, "H", 3.0),   # PQ (between two T)
        13: (62.0, 29.0, "H", 3.2),
        10: (56.0, 21.0, "H", 3.6),
        32: (56.0, 12.2, "H", 2.2),   # G3

        # Eastern hub & generator wings
        16: (75.5, 44.5, "V", 5.8),   # PQ, deg 5
        19: (82.0, 58.0, "H", 3.8),
        33: (92.5, 60.5, "V", 2.2),   # G4
        20: (91.5, 49.0, "H", 3.2),   # PQ
        34: (101.2, 49.0, "V", 2.2),  # G5
        21: (84.0, 35.5, "V", 2.8),   # PQ
        22: (90.5, 27.5, "H", 3.6),
        35: (101.2, 27.5, "V", 2.2),  # G6
        23: (84.0, 17.5, "H", 4.0),   # PQ
        36: (95.5, 13.0, "V", 2.2),   # G7
        24: (75.5, 24.5, "V", 2.8),   # PQ
    }

    # Shift Bus 11 slightly left? Check (13,14): Bus 13 top (63.5,29.0) -> (63.5,35.5)? Better:
    # Make Bus 12 ABOVE at y=36.0, x=52.0? No, Bus 11 at x=49.5, Bus 12 at x=54.5, y=35.5, Bus 13 at x=60.5!
    # Then Bus 13 right side (x=62.5) goes straight UP to y=45.0, then left to Bus 14 bottom! Wait (14,15) starts at Bus 14 right.
    # Let's check:
    buses[11] = (49.5, 29.0, "H", 2.8)
    buses[12] = (54.0, 36.5, "H", 2.8)
    buses[13] = (61.0, 29.0, "H", 3.4)
    buses[10] = (55.2, 21.0, "H", 3.6)
    buses[32] = (55.2, 13.0, "V", 2.2)
    buses[14] = (55.0, 45.0, "H", 4.2)  # bottom port x=58.5 receives (13,14) vertically!
    buses[15] = (66.5, 40.0, "V", 2.8)  # wait or H at (66.5, 39.5)
    buses[15] = (65.5, 39.5, "H", 3.2)

    routes = {
        # West / NY corridor
        (1, 39):  [(14.5, 56.5), (14.5, 16.5)],
        (1, 2):   [(14.5, 56.5), (14.5, 68.0), (19.7, 68.0)],
        (9, 39):  [(24.0, 16.5), (17.9, 16.5)],
        (8, 9):   [(28.0, 23.0), (28.0, 16.5), (24.0, 16.5)],
        (7, 8):   [(38.0, 16.5), (33.0, 16.5), (33.0, 23.0)],
        (5, 8):   [(30.5, 36.0), (30.5, 23.0)],
        (4, 5):   [(30.5, 45.0), (30.5, 36.0)],
        (5, 6):   [(33.0, 36.0), (37.6, 36.0), (37.6, 29.0)],
        (6, 7):   [(38.0, 29.0), (38.0, 16.5)],
        (6, 31):  [(44.0, 29.0), (44.0, 16.5)],
        (6, 11):  [(45.1, 29.0), (46.7, 29.0)],

        # Northwest & North corridor
        (2, 30):  [(24.5, 68.0), (24.5, 76.0)],
        (2, 3):   [(27.5, 68.0), (27.5, 61.5), (30.5, 61.5), (30.5, 57.5)],
        (2, 25):  [(29.3, 68.0), (29.3, 70.5), (39.5, 70.5)],
        (25, 37): [(43.5, 70.5), (43.5, 77.6)],
        (25, 26): [(47.5, 70.5), (57.7, 70.5)],
        (26, 27): [(62.5, 70.5), (62.5, 59.5)],
        (26, 28): [(65.5, 70.5), (65.5, 79.0), (73.0, 79.0)],
        (26, 29): [(67.3, 70.5), (84.0, 70.5)],
        (28, 29): [(79.0, 79.0), (88.0, 79.0), (88.0, 70.5)],
        (29, 38): [(92.0, 70.5), (99.0, 70.5)],
        (17, 27): [(62.5, 49.5), (62.5, 59.5)],

        # Central spine
        (3, 4):   [(32.5, 57.5), (32.5, 45.0)],
        (3, 18):  [(36.7, 57.5), (47.5, 57.5)],
        (17, 18): [(60.0, 49.5), (60.0, 57.5), (47.5, 57.5)],
        (4, 14):  [(36.3, 45.0), (50.8, 45.0)],
        (14, 15): [(59.2, 45.0), (65.5, 45.0), (65.5, 39.5)],
        (15, 16): [(68.7, 39.5), (72.0, 39.5), (72.0, 41.2), (75.5, 41.2)],
        (16, 17): [(75.5, 48.0), (66.5, 48.0), (66.5, 49.5)],

        # South-central loop
        (10, 11): [(52.5, 21.0), (49.5, 21.0), (49.5, 29.0)],
        (10, 13): [(58.0, 21.0), (61.0, 21.0), (61.0, 29.0)],
        (10, 32): [(55.2, 21.0), (55.2, 13.0)],
        (11, 12): [(49.5, 29.0), (49.5, 36.5), (51.2, 36.5)],
        (12, 13): [(56.8, 36.5), (59.2, 36.5), (59.2, 29.0)],
        (13, 14): [(62.8, 29.0), (62.8, 42.5), (55.5, 42.5), (55.5, 45.0)],

        # Eastern hub & generator wings
        (16, 19): [(75.5, 49.5), (79.8, 49.5), (79.8, 58.0)],
        (19, 33): [(83.6, 58.0), (83.6, 60.5), (92.5, 60.5)],
        (19, 20): [(85.8, 58.0), (85.8, 49.0), (88.3, 49.0)],
        (20, 34): [(94.7, 49.0), (101.2, 49.0)],
        (16, 21): [(75.5, 43.2), (84.0, 43.2), (84.0, 35.5)],
        (21, 22): [(84.0, 35.5), (90.5, 35.5), (90.5, 27.5)],
        (22, 35): [(94.1, 27.5), (101.2, 27.5)],
        (22, 23): [(87.8, 27.5), (87.8, 17.5)],
        (23, 36): [(88.0, 17.5), (88.0, 13.0), (95.5, 13.0)],
        (23, 24): [(80.0, 17.5), (80.0, 24.5), (75.5, 24.5)],
        (16, 24): [(75.5, 38.7), (75.5, 27.3)],
    }

    # Quick sanity cleanups so zero segment touches another busbar or leaves a parallel double stub:
    # 1. On Bus 1->2 tripped line: (14.5,56.5)->(14.5,68.0)->(19.7,68.0) - vertical leg length 11.5 mm!
    # 2. On Bus 5->6: (5,6) ends at (37.6,29.0) and (6,7) starts at (38.0,29.0) -> TOO CLOSE! Separate them!
    routes[(5, 6)] = [(33.0, 36.0), (37.2, 36.0), (37.2, 29.0)]
    routes[(6, 7)] = [(39.6, 29.0), (39.6, 16.5), (38.0, 16.5)]
    # 3. On Bus 11: (6,11) enters (46.7,29.0) and (11,12) leaves (49.5,29.0) - crisp!
    # 4. On Bus 23: (22,23) hits (87.8,17.5) and (23,36) leaves (88.0,17.5) -> separate!
    routes[(22, 23)] = [(87.2, 27.5), (87.2, 17.5)]
    routes[(23, 36)] = [(84.0, 17.5), (84.0, 12.8), (95.5, 12.8)]
    buses[36] = (95.5, 12.8, "V", 2.2)
    # 5. On Bus 16: vertical bar x=75.5, y in [38.7, 50.3]
    #    ports: 49.5->19, 48.0->17, 43.2->21, 41.2->15, 38.7->24. All cleanly separated (>=1.5 mm)!
    # 6. On Bus 23->24: (23,24) hits (75.5,24.5) (mid of V bus 24) and (16,24) hits top (75.5,27.3) - clean!
    # 7. Check (13,14): (62.8,29.0)->(62.8,42.5)->(55.5,42.5)->(55.5,45.0). Notice Bus 15 is at (65.5,39.5) H x in [62.3,68.7]!
    #    OH! (62.8, 39.5) crosses Bus 15! Good catch! Move (13,14) via x=60.8 (to left of Bus 15 x>=62.3!) or shift Bus 15 right!
    buses[15] = (67.2, 38.8, "H", 3.0)  # x in [64.2, 70.2]
    routes[(13, 14)] = [(62.2, 29.0), (62.2, 42.2), (55.5, 42.2), (55.5, 45.0)]
    routes[(14, 15)] = [(59.2, 45.0), (67.2, 45.0), (67.2, 38.8)]
    routes[(15, 16)] = [(70.2, 38.8), (72.2, 38.8), (72.2, 41.2), (75.5, 41.2)]
    # 8. Check (14,15) length on seg 0: (59.2,45.0)->(67.2,45.0) = 8.0 mm; seg 1: 6.2 mm.
    # 9. Check Bus 11->12 T: (49.5,29.0)->(49.5,36.5) = 7.5 mm! Double circle fits cleanly!
    # 10. Check Bus 12->13 T: (59.2,36.5)->(59.2,29.0) = 7.5 mm! Double circle fits cleanly!
    # 11. Check Bus 19->20 T: (85.8,58.0)->(85.8,49.0) = 9.0 mm! Double circle fits cleanly!
    # 12. Check Bus 19->33 T: (83.6,60.5)->(92.5,60.5) = 8.9 mm! Double circle fits cleanly!
    # 13. Check Bus 20->34 T: (94.7,49.0)->(101.2,49.0) = 6.5 mm! Double circle fits cleanly!
    # 14. Check Bus 22->35 T: (94.1,27.5)->(101.2,27.5) = 7.1 mm! Double circle fits cleanly!
    # 15. Check Bus 23->36 T: (84.0,12.8)->(95.5,12.8) = 11.5 mm! Double circle fits cleanly!
    # 16. Check Bus 29->38 T: (92.0,70.5)->(99.0,70.5) = 7.0 mm! Double circle fits cleanly!
    # 17. Check Bus 2->30 T: (24.5,68.0)->(24.5,77.2) = 9.2 mm!
    # 18. Check Bus 6->31 T: (44.0,29.0)->(44.0,16.5) = 12.5 mm!
    # 19. Check Bus 10->32 T: (55.2,21.0)->(55.2,12.2) = 8.8 mm!
    # 20. Check Bus 25->37 T: (43.5,70.5)->(43.5,79.2) = 8.7 mm!
    # 21. Check (6,7) marker on seg 0: (39.6,29.0)->(39.6,16.5) = 12.5 mm!
    # 22. Check (3,4) marker on seg 0: (32.5,57.5)->(32.5,45.0) = 12.5 mm!
    # 23. Check (1,2) marker on seg 0: (14.5,56.5)->(14.5,68.0) = 11.5 mm!
    # 24. Fix (19,33) vs (19,20) spacing on Bus 19 H (82.0,58.0, 3.8 => x in [78.2,85.8]):
    buses[19] = (82.2, 58.0, "H", 4.0)  # x in [78.2, 86.2]
    routes[(16, 19)] = [(75.5, 49.5), (79.5, 49.5), (79.5, 58.0)]
    routes[(19, 33)] = [(82.8, 58.0), (82.8, 60.5), (92.5, 60.5)]
    routes[(19, 20)] = [(85.6, 58.0), (85.6, 49.0), (88.3, 49.0)]
    # 25. Fix (12,13) vs (13,14) spacing on Bus 13: bus 13 x in [57.6, 64.4]
    #     ports: 59.2->12, 61.0->10, 62.2->14 (clean >= 1.2 mm)
    # 26. Fix (26,27) vs (26,28) vs (26,29): bus 26 x in [57.7, 67.3]
    #     ports: 57.7->25, 62.5->27, 65.5->28, 67.3->29.
    # 27. Check (28,29): bus 28 x in [73.0,79.0] at y=79.0; route (28,29) hits (88.0,70.5) (mid of bus 29).
    #     Wait check (26,29): hits (84.0,70.5) (left end of bus 29).
    # 28. Check (2,25): (29.3,68.0)->(29.3,70.5)->(39.5,70.5) — nice!
    # 29. Check (3,4) vs (2,3) on Bus 3: bus 3 x in [28.3,36.7] at y=57.5; ports 30.5->2, 32.5->4, 36.7->18.
    # 30. Check (1,39) hits (14.5,16.5) mid of Bus 39 H [11.1,17.9].

    # Check (13,14) vs Bus 15: bus 15 x=[64.2,70.2], (13,14) at x=62.2 -> 2.0 mm clearance!
    # Check (6,7) vs Bus 7: Bus 7 V at x=38.0, y in [13.9,19.1]. (6,7) goes (39.6,29.0)->(39.6,16.5)->(38.0,16.5) -> orthogonal entry!
    # Check (16,24) vs Bus 16: Bus 16 V at x=75.5, y in [38.7,50.3]. (16,24) goes (75.5,38.7)->(75.5,27.3) - exact vertical!
    # Check (17,18) vs Bus 17: Bus 17 H at y=49.5, x in [58.5,66.5]. ports 60.0->18, 62.5->27, 66.5->16.
    # Check (21,22) vs Bus 22: Bus 22 H at y=27.5, x in [86.9,94.1]. ports 87.2->23, 90.5->21, 94.1->35.
    #    Make 23 port slightly left: buses[22] = (90.5,27.5,"H",3.8) -> x in [86.7,94.3], (22,23) at 87.2, (22,35) from 94.3 to 101.2!
    buses[22] = (90.5, 27.5, "H", 3.8)
    routes[(22, 35)] = [(94.3, 27.5), (101.2, 27.5)]
    routes[(22, 23)] = [(87.2, 27.5), (87.2, 17.5)]

    # Generator circles (cx, cy, radius) connected via crisp short perpendicular stubs
    # Notice: radius = 2.45 mm, stub length = 2.2 mm from busbar to circle edge
    gen_specs: dict[int, tuple[float, float, str, Pt, tuple[str, float, float]]] = {
        # bus: (circle_cx, circle_cy, name, bus_stub_pt, (lbl_anchor, lx, ly))
        30: (24.5, 80.7, "G1",  (24.5, 76.0), ("west", 27.6, 80.7)),
        31: (44.0, 11.7, "G2",  (44.0, 16.5), ("east", 40.9, 11.7)),
        32: (60.0, 13.0, "G3",  (55.2, 13.0), ("west", 63.1, 13.0)),
        33: (97.3, 60.5, "G4",  (92.5, 60.5), ("west", 100.3, 60.5)),
        34: (106.0, 49.0,"G5",  (101.2, 49.0),("south", 106.0, 52.0)),
        35: (106.0, 27.5,"G6",  (101.2, 27.5),("south", 106.0, 30.5)),
        36: (100.3, 12.8,"G7",  (95.5, 12.8), ("south", 100.3, 15.8)),
        37: (43.5, 82.3, "G8",  (43.5, 77.6), ("west", 46.6, 82.3)),
        38: (103.8, 70.5,"G9",  (99.0, 70.5), ("south", 103.8, 73.5)),
        39: (14.5, 11.7, "G10", (14.5, 16.5), ("east", 11.4, 11.7)),
    }
    gen_r = 2.40
    gen_circles = {b: (cx, cy, gen_r) for b, (cx, cy, _, _, _) in gen_specs.items()}

    # Transformer & tripped-line marker placement: (seg_idx, frac, 'T'|'X')
    marker_specs: dict[tuple[int, int], tuple[int, float, str]] = {
        # 12 transformers
        (2, 30):  (0, 0.50, "T"),
        (6, 31):  (0, 0.50, "T"),
        (10, 32): (0, 0.50, "T"),
        (11, 12): (0, 0.50, "T"),
        (12, 13): (1, 0.50, "T"),
        (19, 20): (0, 0.50, "T"),
        (19, 33): (1, 0.50, "T"),
        (20, 34): (0, 0.50, "T"),
        (22, 35): (0, 0.50, "T"),
        (23, 36): (1, 0.50, "T"),
        (25, 37): (0, 0.50, "T"),
        (29, 38): (0, 0.50, "T"),
        # 4 held-out tripped lines
        (1, 2):   (0, 0.50, "X"),
        (3, 4):   (0, 0.50, "X"),
        (6, 7):   (0, 0.50, "X"),
        (14, 15): (0, 0.50, "X"),
    }

    # Exact 19 PQ load arrows: bus -> (start_on_busbar, tip)
    pq_arrows: dict[int, tuple[Pt, Pt]] = {
        3:  ((34.8, 57.5), (34.8, 53.3)),
        4:  ((34.8, 45.0), (34.8, 40.8)),
        7:  ((38.0, 14.3), (34.0, 14.3)),
        8:  ((30.5, 23.0), (30.5, 18.8)),
        12: ((54.0, 36.5), (54.0, 32.3)),
        15: ((65.5, 39.5), (65.5, 35.3)),
        16: ((75.5, 46.0), (79.7, 46.0)),
        18: ((47.5, 59.5), (51.7, 59.5)),
        20: ((91.5, 49.0), (91.5, 44.8)),
        21: ((84.0, 35.5), (79.8, 35.5)),
        23: ((82.0, 17.5), (82.0, 13.3)),
        24: ((75.5, 23.0), (71.3, 23.0)),
        25: ((41.0, 70.5), (41.0, 74.7)),
        26: ((60.0, 70.5), (60.0, 74.7)),
        27: ((62.5, 59.5), (66.7, 59.5)),  # wait Bus 27 is H -> stub from right end (65.3,59.5)! Fix below
        28: ((76.0, 79.0), (76.0, 83.2)),
        29: ((89.8, 70.5), (89.8, 74.7)),
        31: ((42.1, 16.5), (42.1, 20.7)),
        39: ((11.7, 16.5), (11.7, 12.3)),  # check clearance vs G10 (14.5,11.7,r=2.40) -> left edge x=12.1! Move left!
    }
    pq_arrows[27] = ((64.5, 59.5), (64.5, 55.3))
    pq_arrows[28] = ((74.5, 79.0), (74.5, 83.0))
    pq_arrows[39] = ((11.7, 16.5), (11.7, 20.7))
    # Also ensure PQ arrows for 28 and 18 depart perpendicularly from their busbars!
    # Bus 27 is H (62.5,59.5,2.8) -> (64.5,59.5) down to (64.5,55.3) is perpendicular!
    # Bus 28 is H (76.0,79.0,3.0) -> (74.5,79.0) up to (74.5,83.0) is perpendicular!
    # Bus 18 is V (47.5,57.5,2.8) -> (47.5,59.5) right to (51.7,59.5) is perpendicular!
    # Bus 16 is V (75.5,44.5,5.8) -> (75.5,46.0) right to (79.7,46.0) is perpendicular!
    # Bus 15 is H (67.2,38.8,3.0) -> use (67.2,38.8) down to (67.2,34.6)!
    pq_arrows[15] = ((67.2, 38.8), (67.2, 34.6))
    # Bus 31 is H (44.0,16.5,2.4) -> left port (42.1,16.5) up to (42.1,20.7)!
    # Bus 25 is H -> (41.0,70.5) up to (41.0,74.7)
    # Bus 26 is H -> (60.0,70.5) up to (60.0,74.7)
    # Bus 29 is H -> (89.8,70.5) up to (89.8,74.7)
    # Bus 39 is H -> (11.7,16.5) up to (11.7,20.7) (well clear of G10!)
    # Bus 12 is H -> (54.0,36.5) down to (54.0,32.3)
    # Bus 21 is V -> (84.0,35.5) left to (79.8,35.5)
    # Bus 24 is V -> (75.5,23.0) left to (71.3,23.0)
    # Bus 7 is V -> (38.0,14.5) left to (33.8,14.5)
    pq_arrows[7] = ((38.0, 14.5), (33.8, 14.5))
    # Wait check Bus 7 PQ arrow (38.0,14.5)->(33.8,14.5) vs (7,8) [(38.0,16.5),(33.0,16.5),(33.0,23.0)] -> 2.0 mm below!
    # Check Bus 20 PQ arrow (91.5,49.0)->(91.5,44.8) clear of everything!
    # Check Bus 23 PQ arrow (82.0,17.5)->(82.0,13.3) clear of (23,36) at x=84.0!
    assert set(pq_arrows.keys()) == set(pq_buses), "PQ arrows must match ANDES PQ buses"

    # Run strict geometric verifier!
    verify_orthogonal_layout(buses, routes, edges, gen_circles, pq_arrows, marker_specs)

    # Bus number label placement: (anchor, x, y)
    bus_lbl: dict[int, tuple[str, float, float]] = {
        1:  ("east",  11.0, 56.5),
        2:  ("south", 21.8, 69.2),
        3:  ("north", 29.8, 56.3),
        4:  ("east",  27.8, 45.0),
        5:  ("south", 28.5, 37.2),
        6:  ("south", 41.3, 30.2),
        7:  ("south", 37.4, 19.8),
        8:  ("north", 34.4, 21.8),
        9:  ("north", 24.0, 13.0),
        10: ("south", 52.8, 22.2),
        11: ("north", 48.2, 27.8),
        12: ("south", 54.0, 37.7),
        13: ("north", 63.4, 27.8),
        14: ("south", 53.0, 46.2),
        15: ("north", 69.2, 37.6),
        16: ("west",  76.4, 47.6),
        17: ("north", 62.5, 48.3),
        18: ("east",  46.6, 59.8),
        19: ("south", 80.2, 59.2),
        20: ("south", 91.5, 50.2),
        21: ("south east", 83.2, 36.2),
        22: ("north", 91.2, 26.3),
        23: ("south", 83.6, 18.6),
        24: ("north", 75.5, 20.8),
        25: ("north", 43.5, 69.3),
        26: ("north", 60.0, 69.3),
        27: ("east",  58.9, 59.5),
        28: ("north", 76.0, 77.8),
        29: ("north", 86.2, 69.3),
        30: ("east",  21.4, 76.0),
        31: ("west",  47.2, 16.5),
        32: ("east",  54.2, 13.0),
        33: ("south", 92.5, 63.4),
        34: ("south", 101.2, 52.0),
        35: ("south", 101.2, 30.5),
        36: ("south", 95.5, 15.8),
        37: ("east",  40.4, 77.6),
        38: ("south", 99.0, 73.5),
        39: ("north", 19.6, 15.3),
    }

    # ======================================================================
    # Build TikZ code for Panel (a)
    # ======================================================================
    branch_tex: list[str] = []
    marker_tex: list[str] = []
    for pair in sorted(routes.keys()):
        pts = routes[pair]
        path_str = " -- ".join(f"({x:.2f},{y:.2f})" for x, y in pts)
        if pair in tripped:
            branch_tex.append(f"\\draw[pubRed, line width=1.18pt, line join=miter] {path_str};")
        else:
            branch_tex.append(f"\\draw[black!82, line width=0.58pt, line join=miter] {path_str};")

        if pair in marker_specs:
            sidx, frac, mtype = marker_specs[pair]
            p, q = pts[sidx], pts[sidx + 1]
            mx = p[0] + frac * (q[0] - p[0])
            my = p[1] + frac * (q[1] - p[1])
            dx, dy = q[0] - p[0], q[1] - p[1]
            L = math.hypot(dx, dy)
            ux, uy = dx / L, dy / L
            if mtype == "T":
                c1x, c1y = mx - 0.72 * ux, my - 0.72 * uy
                c2x, c2y = mx + 0.72 * ux, my + 0.72 * uy
                marker_tex.append(
                    f"\\draw[black!88, fill=white, line width=0.50pt] ({c1x:.2f},{c1y:.2f}) circle[radius=1.22mm];"
                )
                marker_tex.append(
                    f"\\draw[black!88, fill=white, line width=0.50pt] ({c2x:.2f},{c2y:.2f}) circle[radius=1.22mm];"
                )
                marker_tex.append(
                    f"\\draw[black!88, line width=0.50pt] ({c1x:.2f},{c1y:.2f}) circle[radius=1.22mm];"
                )
            else:  # 'X' open-breaker / tripped line marker
                marker_tex.append(
                    f"\\fill[white] ({mx:.2f},{my:.2f}) circle[radius=1.55mm];"
                )
                marker_tex.append(
                    f"\\draw[pubRed, line width=0.98pt] ({mx-1.22:.2f},{my-1.22:.2f}) -- ({mx+1.22:.2f},{my+1.22:.2f}) "
                    f"({mx-1.22:.2f},{my+1.22:.2f}) -- ({mx+1.22:.2f},{my-1.22:.2f});"
                )

    # PQ load arrows (filled IEEE triangles)
    pq_tex: list[str] = []
    for b in pq_buses:
        (x0, y0), (x1, y1) = pq_arrows[b]
        pq_tex.append(
            f"\\draw[-{{Triangle[length=1.65mm, width=1.25mm]}}, pubSlate!95, line width=0.54pt] "
            f"({x0:.2f},{y0:.2f}) -- ({x1:.2f},{y1:.2f});"
        )

    # Busbars + labels + Generator AC sources + PMU markers
    bus_tex: list[str] = []
    gen_tex: list[str] = []
    lbl_tex: list[str] = []
    for b in range(1, 40):
        a, c = seg_endpoints_of_bus(buses[b])
        bus_tex.append(
            f"\\draw[black, line width=1.90pt, line cap=butt] ({a[0]:.2f},{a[1]:.2f}) -- ({c[0]:.2f},{c[1]:.2f});"
        )
        anch, lx, ly = bus_lbl[b]
        if b == 39:
            lbl_tex.append(
                f"\\node[blbl, anchor=north west] at (15.2, 15.2) {{39\\,(slack)}};"
            )
        else:
            lbl_tex.append(
                f"\\node[blbl, anchor={anch}] at ({lx:.2f},{ly:.2f}) {{{b}}};"
            )

    for b, (gx, gy, gname, (sx, sy), (lanch, lx, ly)) in gen_specs.items():
        # Stub from busbar to circle edge
        vx, vy = gx - sx, gy - sy
        L = math.hypot(vx, vy)
        ex, ey = gx - gen_r * vx / L, gy - gen_r * vy / L
        gen_tex.append(f"\\draw[black!85, line width=0.60pt] ({sx:.2f},{sy:.2f}) -- ({ex:.2f},{ey:.2f});")
        # IEEE generator circle with AC sinewave
        gen_tex.append(
            f"\\draw[pubNavy, fill=pubNavy!6, line width=0.72pt] ({gx:.2f},{gy:.2f}) circle[radius={gen_r:.2f}mm];"
        )
        gen_tex.append(f"\\drawACWave{{{gx:.2f}}}{{{gy:.2f}}}{{pubNavy}}")
        gen_tex.append(
            f"\\node[font=\\fontsize{{6.0}}{{6.2}}\\selectfont\\bfseries, text=pubNavy, anchor={lanch}] "
            f"at ({lx:.2f},{ly:.2f}) {{{gname}}};"
        )
        # Crimson PMU square mounted directly on generator terminal busbar
        gen_tex.append(
            f"\\fill[pubRed, draw=black!85, line width=0.28pt] ({sx-0.68:.2f},{sy-0.68:.2f}) rectangle ({sx+0.68:.2f},{sy+0.68:.2f});"
        )

    # Kron-reduced 10-generator internal graph (Panel b bottom)
    kron_nodes: list[Pt] = []
    kcx, kcy, krx, kry = 138.9, 25.4, 18.2, 10.6
    for i in range(10):
        ang = math.radians(90 - i * 36)
        kron_nodes.append((kcx + krx * math.cos(ang), kcy + kry * math.sin(ang)))

    kron_bg_edges: list[str] = []
    kron_fg_edges: list[str] = []
    kron_trip_edges: list[str] = []
    trip_pairs = {(0, 1), (0, 2), (3, 4)}
    for i in range(10):
        for j in range(i + 1, 10):
            x1, y1 = kron_nodes[i]
            x2, y2 = kron_nodes[j]
            if (i, j) in trip_pairs:
                kron_trip_edges.append(
                    f"\\draw[pubRed!88, dashed, line width=0.78pt] ({x1:.2f},{y1:.2f}) -- ({x2:.2f},{y2:.2f});"
                )
            elif (j - i) in (1, 9):
                kron_fg_edges.append(
                    f"\\draw[pubTeal!72, line width=0.46pt] ({x1:.2f},{y1:.2f}) -- ({x2:.2f},{y2:.2f});"
                )
            else:
                kron_bg_edges.append(
                    f"\\draw[pubTeal!22, line width=0.24pt] ({x1:.2f},{y1:.2f}) -- ({x2:.2f},{y2:.2f});"
                )

    kron_nodes_tex: list[str] = []
    for i, (nx, ny) in enumerate(kron_nodes, 1):
        kron_nodes_tex.append(
            f"\\draw[pubNavy, fill=white, line width=0.60pt] ({nx:.2f},{ny:.2f}) circle[radius=2.50mm];"
        )
        kron_nodes_tex.append(
            f"\\node[font=\\fontsize{{5.7}}{{5.7}}\\selectfont, text=pubNavy] at ({nx:.2f},{ny:.2f}) {{$E_{{{i}}}$}};"
        )

    tex = r"""\documentclass[10pt]{article}
\usepackage[paperwidth=165.0mm,paperheight=98.0mm,margin=0pt]{geometry}
\usepackage[T1]{fontenc}
\usepackage{stix,amsmath,amssymb,bm,tikz}
\usetikzlibrary{arrows.meta,calc}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\setlength{\topskip}{0pt}

\definecolor{pubNavy}{HTML}{1B365D}
\definecolor{pubRed}{HTML}{B22222}
\definecolor{pubTeal}{HTML}{0E7C7B}
\definecolor{pubSlate}{HTML}{4A5568}

\DeclareMathSizes{7.4}{7.4}{5.8}{5.6}
\DeclareMathSizes{7.0}{7.0}{5.7}{5.5}
\DeclareMathSizes{6.6}{6.6}{5.7}{5.5}
\DeclareMathSizes{6.5}{6.5}{5.6}{5.5}
\DeclareMathSizes{6.2}{6.2}{5.6}{5.5}
\DeclareMathSizes{6.0}{6.0}{5.6}{5.5}
\DeclareMathSizes{5.8}{5.8}{5.5}{5.5}
\DeclareMathSizes{5.7}{5.7}{5.5}{5.5}
\DeclareMathSizes{5.6}{5.6}{5.5}{5.5}

\newcommand{\drawACWave}[3]{%
  \draw[#3, line width=0.62pt]
    ({#1-1.22},#2) sin ({#1-0.61},{#2+0.72}) cos (#1,#2)
    sin ({#1+0.61},{#2-0.72}) cos ({#1+1.22},#2);
}

\newcommand{\drawInductorH}[3]{%
  \pgfmathsetmacro{\lstep}{#3/3.0}
  \pgfmathsetmacro{\lrad}{\lstep/2.0}
  \draw[black!88, line width=0.55pt]
    (#1,#2) arc[start angle=180, end angle=0, radius=\lrad mm]
            arc[start angle=180, end angle=0, radius=\lrad mm]
            arc[start angle=180, end angle=0, radius=\lrad mm];
}

\newcommand{\drawGround}[2]{%
  \draw[pubSlate!95, line width=0.52pt]
    ({#1-1.7},#2) -- ({#1+1.7},#2)
    ({#1-1.15},{#2-0.75}) -- ({#1+1.15},{#2-0.75})
    ({#1-0.55},{#2-1.50}) -- ({#1+0.55},{#2-1.50});
}

\begin{document}
\noindent\begin{tikzpicture}[
  x=1mm, y=1mm,
  >={Stealth[length=1.25mm, width=0.82mm]},
  ptitle/.style={font=\fontsize{7.4}{8.2}\selectfont\bfseries, text=black, anchor=west},
  leg/.style={font=\fontsize{6.2}{6.8}\selectfont, text=black, anchor=west},
  blbl/.style={font=\fontsize{5.7}{5.9}\selectfont, text=black, inner sep=0.5pt}
]
\useasboundingbox (0,0) rectangle (165.0,98.0);
\fill[white] (0,0) rectangle (165.0,98.0);

% ==========================================================================
% FRAMELESS TOP INLINE LEGEND (y = 94.6 mm)
% ==========================================================================
\draw[pubNavy, fill=pubNavy!6, line width=0.66pt] (7.5, 94.6) circle[radius=1.80mm];
\draw[pubNavy, line width=0.56pt] (6.55, 94.6) sin (7.02, 95.15) cos (7.5, 94.6) sin (7.98, 94.05) cos (8.45, 94.6);
\node[leg] at (10.1, 94.6) {GENROU (buses 30--39)};

\draw[black, line width=1.85pt, line cap=butt] (43.2, 94.6) -- (47.2, 94.6);
\fill[pubRed, draw=black!85, line width=0.28pt] (44.52, 93.92) rectangle (45.88, 95.28);
\node[leg] at (48.2, 94.6) {Busbar and PMU};

\draw[black!88, fill=white, line width=0.48pt] (71.6, 94.6) circle[radius=1.10mm];
\draw[black!88, fill=white, line width=0.48pt] (73.0, 94.6) circle[radius=1.10mm];
\draw[black!88, line width=0.48pt] (71.6, 94.6) circle[radius=1.10mm];
\node[leg] at (75.0, 94.6) {Transformer (12)};

\draw[-{Triangle[length=1.65mm, width=1.25mm]}, pubSlate!95, line width=0.54pt] (97.6, 94.6) -- (101.5, 94.6);
\node[leg] at (102.4, 94.6) {PQ load (19)};

\draw[pubRed, line width=1.15pt] (121.0, 94.6) -- (127.2, 94.6);
\fill[white] (124.1, 94.6) circle[radius=1.15mm];
\draw[pubRed, line width=0.90pt] (123.2, 93.7) -- (125.0, 95.5) (123.2, 95.5) -- (125.0, 93.7);
\node[leg] at (128.2, 94.6) {Held-out trip (App.~B.1)};

% ==========================================================================
% PANEL (a): IEEE 39-bus Orthogonal Single-Line Diagram
% ==========================================================================
\draw[pubSlate!55, line width=0.48pt] (1.4, 3.2) rectangle (111.4, 91.2);
\node[ptitle] at (3.2, 88.2) {(a) IEEE 39-bus New England test grid (34 lines, 12 transformers)};

% --- Orthogonal branches ---
""" + "\n".join(branch_tex) + "\n\n% --- PQ load arrows ---\n" + "\n".join(pq_tex) + "\n\n% --- Transformer & trip markers ---\n" + "\n".join(marker_tex) + "\n\n% --- IEEE busbars ---\n" + "\n".join(bus_tex) + "\n\n% --- Generator AC sources & PMU markers ---\n" + "\n".join(gen_tex) + "\n\n% --- Bus labels ---\n" + "\n".join(lbl_tex) + r"""

\node[font=\fontsize{5.7}{6.1}\selectfont, text=pubSlate, anchor=west] at (3.2, 5.2) {Held-out trips: (1,2), (3,4), (6,7), (14,15); ANDES IEEE 39-bus topology};

% ==========================================================================
% PANEL (b): Physical Network Y_bus -> Kron Reduction Y_red
% ==========================================================================
\draw[pubSlate!55, line width=0.48pt] (114.2, 3.2) rectangle (163.6, 91.2);
\node[ptitle] at (115.8, 88.2) {(b) Kron reduction (Eq.~7)};

% Top Sub-box: Physical equivalent network Y_bus
\draw[pubSlate!60, fill=black!2, line width=0.46pt] (116.4, 52.8) rectangle (161.4, 84.4);
\node[font=\fontsize{6.5}{6.9}\selectfont\bfseries, text=black] at (138.9, 81.8) {Physical network $Y_{\mathrm{bus}}$};

% Dashed partition shading: internal g vs passive ell
\draw[pubNavy!45, fill=pubNavy!3, dashed, line width=0.42pt] (117.7, 57.2) rectangle (133.2, 79.0);
\draw[pubSlate!55, fill=white, dashed, line width=0.42pt] (135.4, 57.2) rectangle (160.1, 79.0);

% Internal source E_1 -> jX'_{d,1} -> Busbar 1 (with PMU)
\draw[pubNavy, fill=pubNavy!6, line width=0.66pt] (121.4, 73.0) circle[radius=2.20mm];
\drawACWave{121.4}{73.0}{pubNavy}
\node[font=\fontsize{5.7}{5.7}\selectfont, text=pubNavy] at (121.4, 69.0) {$E_1$};
\draw[black!85, line width=0.55pt] (123.6, 73.0) -- (125.0, 73.0);
\drawInductorH{125.0}{73.0}{5.8}
\node[font=\fontsize{5.7}{5.7}\selectfont, text=black] at (127.9, 76.0) {$jX'_{d,1}$};
\draw[black!85, line width=0.55pt] (130.8, 73.0) -- (132.4, 73.0);
\draw[black, line width=1.65pt, line cap=butt] (132.4, 70.6) -- (132.4, 75.4);
\fill[pubRed, draw=black!85, line width=0.25pt] (131.8, 74.1) rectangle (133.0, 75.3);

% Vertical ellipsis indicating N_g internal sources
\fill[pubNavy!70] (121.4, 66.8) circle[radius=0.35mm] (121.4, 65.4) circle[radius=0.35mm] (121.4, 64.0) circle[radius=0.35mm];

% Internal source E_{N_g} -> jX'_{d,N_g} -> Busbar N_g (with PMU)
\draw[pubNavy, fill=pubNavy!6, line width=0.66pt] (121.4, 61.2) circle[radius=2.20mm];
\drawACWave{121.4}{61.2}{pubNavy}
\node[font=\fontsize{5.7}{5.7}\selectfont, text=pubNavy, anchor=west] at (124.2, 59.3) {$E_{N_g}$};
\draw[black!85, line width=0.55pt] (123.6, 61.2) -- (125.0, 61.2);
\drawInductorH{125.0}{61.2}{5.8}
\node[font=\fontsize{5.7}{5.7}\selectfont, text=black] at (127.9, 64.3) {$jX'_{d,N_g}$};
\draw[black!85, line width=0.55pt] (130.8, 61.2) -- (132.4, 61.2);
\draw[black, line width=1.65pt, line cap=butt] (132.4, 59.0) -- (132.4, 63.6);
\fill[pubRed, draw=black!85, line width=0.25pt] (131.8, 62.3) rectangle (133.0, 63.5);

% Passive network buses & impedance boxes z_ij + shunt load Y_L
\draw[black!82, line width=0.55pt] (132.4, 73.0) -- (137.4, 73.0);
\draw[black!82, line width=0.55pt] (132.4, 61.2) -- (137.4, 61.2);
\draw[black, line width=1.65pt, line cap=butt] (137.4, 69.8) -- (137.4, 76.0);
\draw[black, line width=1.65pt, line cap=butt] (137.4, 59.0) -- (137.4, 65.2);

% Transmission impedance z_12 between upper and lower passive busbars
\draw[black!82, line width=0.52pt] (137.4, 71.2) -- (140.4, 71.2) -- (140.4, 69.2);
\draw[pubSlate, fill=pubSlate!8, line width=0.45pt] (138.6, 65.0) rectangle (142.2, 69.4);
\node[font=\fontsize{5.7}{5.7}\selectfont, text=black] at (140.4, 67.2) {$z$};
\draw[black!82, line width=0.52pt] (140.4, 65.0) -- (140.4, 63.2) -- (137.4, 63.2);

% Horizontal line impedances z_ij to third passive busbar
\draw[black!82, line width=0.52pt] (137.4, 74.0) -- (142.4, 74.0);
\draw[pubSlate, fill=pubSlate!8, line width=0.45pt] (142.4, 72.5) rectangle (148.0, 75.5);
\node[font=\fontsize{5.7}{5.7}\selectfont, text=black] at (145.2, 74.0) {$z_{ij}$};
\draw[black!82, line width=0.52pt] (148.0, 74.0) -- (151.6, 74.0) -- (151.6, 70.6);

\draw[black!82, line width=0.52pt] (137.4, 61.2) -- (142.4, 61.2);
\draw[pubSlate, fill=pubSlate!8, line width=0.45pt] (142.4, 59.7) rectangle (148.0, 62.7);
\node[font=\fontsize{5.7}{5.7}\selectfont, text=black] at (145.2, 61.2) {$z_{jk}$};
\draw[black!82, line width=0.52pt] (148.0, 61.2) -- (151.6, 61.2) -- (151.6, 64.6);

% Third passive busbar with grounded shunt load Y_L
\draw[black, line width=1.65pt, line cap=butt] (151.6, 64.2) -- (151.6, 71.0);
\draw[black!82, line width=0.52pt] (151.6, 67.6) -- (156.2, 67.6) -- (156.2, 65.8);
\draw[pubSlate, fill=pubSlate!8, line width=0.46pt] (153.6, 62.2) rectangle (158.8, 65.8);
\node[font=\fontsize{5.7}{5.7}\selectfont, text=black] at (156.2, 64.0) {$Y_L$};
\draw[pubSlate!95, line width=0.52pt] (156.2, 62.2) -- (156.2, 60.6);
\drawGround{156.2}{60.6}

% Partition captions inside top box
\node[font=\fontsize{5.7}{5.9}\selectfont, text=pubNavy] at (125.5, 55.0) {internal $g$};
\node[font=\fontsize{5.7}{5.9}\selectfont, text=pubSlate] at (147.8, 55.0) {passive $\ell$ (loads folded)};

% Middle Schur-complement arrow + equation box
\draw[->, pubTeal!90!black, line width=1.00pt] (138.9, 52.5) -- (138.9, 42.1);
\node[fill=white, draw=pubTeal!78, line width=0.46pt, inner sep=1.9pt, font=\fontsize{6.5}{7.1}\selectfont] at (138.9, 47.4) {$Y_{\mathrm{red}} = Y_{gg} - Y_{g\ell}\,Y_{\ell\ell}^{-1}Y_{\ell g}$};

% Bottom Sub-box: Internal graph Y_red
\draw[pubTeal!78!black, fill=pubTeal!4, line width=0.50pt] (116.4, 6.0) rectangle (161.4, 41.6);
\node[font=\fontsize{6.5}{6.9}\selectfont\bfseries, text=black] at (138.9, 39.8) {Internal graph $Y_{\mathrm{red}}$ ($\bm{I} = Y_{\mathrm{red}}\bm{E}$)};

""" + "\n".join(kron_bg_edges) + "\n" + "\n".join(kron_fg_edges) + "\n" + "\n".join(kron_trip_edges) + "\n" + "\n".join(kron_nodes_tex) + r"""

% Callout for updated post-outage admittance (clean pocket clear of E_4, E_5 and E_2)
\node[font=\fontsize{5.8}{6.0}\selectfont, text=pubRed!90!black, inner sep=0.6pt] at (156.2, 13.0) {$\Delta Y_{\mathrm{red}}$};
\draw[pubRed!78, line width=0.42pt] (155.4, 14.5) -- (153.2, 18.8);
\node[font=\fontsize{5.8}{6.2}\selectfont, text=pubRed!90!black, align=center] at (138.9, 8.8) {Line trip updates only $Y_{\mathrm{red}}$ (no retraining)};

\end{tikzpicture}
\end{document}
"""

    out_tex = Path("ROM/EPSR_submission/repro/fig2_grid.tex")
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text(tex, encoding="utf-8")
    print(f"Wrote {out_tex} ({len(tex)} chars)")


if __name__ == "__main__":
    main()
