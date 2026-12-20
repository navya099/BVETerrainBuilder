"""교량·터널 시/종점 위치 판별

xlsx 구조물표의 측점은 설계 지형(수치지도)에서 정해진 값이라 DEM 지형에서는 교량 끝이 절토부에
놓이거나 갱문이 너무 깊은 곳에 놓이는 등 맞지 않을 수 있습니다. 노선 종단(지반고 - 시공기면고)
으로 구조물 위치를 판별합니다.

- xlsx: 구조물표 그대로 사용
- adjust: 구조물표의 시/종점이 기준에 맞지 않으면 가장 가까운 기준 지점으로 옮김
  (교량: 성토고 = bridge_fill, 터널: 절토고 = tunnel_cut, 최대 max_shift 이내)
- auto: 구조물표를 쓰지 않고 성토고/절토고 기준으로 교량·터널 구간을 새로 만듦
"""
import csv
import logging
from dataclasses import dataclass

import numpy as np

MODES = {"xlsx": "xlsx 그대로", "adjust": "xlsx 보정", "auto": "자동 판별"}

# 시/종점이 적합하다고 보는 범위: 기준 높이 × [하한, 상한]
_SUITABLE_LO = 0.5
_SUITABLE_HI = 1.5


@dataclass(frozen=True)
class PlacementSpec:
    """구조물 위치 판별 설정 (높이·거리 단위 m)"""
    mode: str = "adjust"
    bridge_fill: float = 10.0    # 교량 시/종점 성토고 (시공기면 - 지반고)
    tunnel_cut: float = 20.0     # 터널 시/종점 절토고 (지반고 - 시공기면)
    max_shift: float = 200.0     # adjust: 시/종점 최대 이동 거리
    min_bridge: float = 25.0     # auto: 이보다 짧은 교량은 만들지 않음
    min_tunnel: float = 50.0     # auto: 이보다 짧은 터널은 만들지 않음
    merge_gap: float = 100.0     # auto: 같은 종류 구조물 사이 토공이 이보다 짧으면 하나로 합침
    step: float = 5.0            # 종단 샘플 간격

    def validate(self):
        if self.mode not in MODES:
            raise ValueError(f"구조물 위치 모드가 올바르지 않습니다: {self.mode}")
        for name in ("bridge_fill", "tunnel_cut", "step"):
            if not getattr(self, name) > 0:
                raise ValueError(f"구조물 위치 {name} 값은 0보다 커야 합니다: {getattr(self, name)}")
        for name in ("max_shift", "min_bridge", "min_tunnel", "merge_gap"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"구조물 위치 {name} 값은 0 이상이어야 합니다: {getattr(self, name)}")
        return self

    def describe(self):
        if self.mode == "xlsx":
            return "구조물 위치: xlsx 그대로"
        text = (f"구조물 위치: {MODES[self.mode]} (교량 성토고 {self.bridge_fill:g}m, "
                f"터널 절토고 {self.tunnel_cut:g}m")
        if self.mode == "adjust":
            text += f", 최대 이동 {self.max_shift:g}m"
        return text + ")"


@dataclass
class PlacementChange:
    """판별 결과 한 줄 (보고서용)"""
    kind: str           # bridge / tunnel
    name: str
    old_start: float    # auto 모드에서 새로 만든 구조물은 nan
    old_end: float
    new_start: float
    new_end: float
    status: str         # 유지 / 이동 / 경고 / 생성
    note: str = ""


class GroundProfile:
    """노선 종단: 측점별 (지반고 - 시공기면고). 양수 = 절토, 음수 = 성토"""

    def __init__(self, stations, height):
        s = np.asarray(stations, dtype=np.float64)
        h = np.asarray(height, dtype=np.float64)
        order = np.argsort(s)
        s, h = s[order], h[order]
        ok = np.isfinite(h)
        if ok.sum() < 2:
            raise ValueError("종단 지반고가 부족합니다 (DEM 범위 확인)")
        # DEM 빈 값은 앞뒤 값으로 보간
        self.s = s
        self.h = np.interp(s, s[ok], h[ok])

    @classmethod
    def from_alignment(cls, main_al, ground_fn, step=5.0):
        """본선 raildata(시공기면 좌표)를 step 간격으로 보간하고 ground_fn으로 지반고를 구함"""
        rails = [r for r in main_al.raildata if r]
        st = np.array([r.station for r in rails], dtype=np.float64)
        xyz = np.array([(r.coord.x, r.coord.y, r.coord.z) for r in rails], dtype=np.float64)
        order = np.argsort(st)
        st, xyz = st[order], xyz[order]
        s = np.arange(st[0], st[-1] + step * 0.5, step)
        s[-1] = min(s[-1], st[-1])
        x, y, z = (np.interp(s, st, xyz[:, i]) for i in range(3))
        g = ground_fn(np.c_[x, y])
        return cls(s, np.asarray(g, dtype=np.float64) - z)

    def value(self, kind):
        """교량이면 성토고, 터널이면 절토고 (클수록 구조물 쪽)"""
        return -self.h if kind == "bridge" else self.h

    def at(self, kind, station):
        return float(np.interp(station, self.s, self.value(kind)))


_TOUCH_M = 1.0  # 이보다 가까이 맞붙은 구조물은 연결하지 않음
_FIXED_KEYS = ("utype", "box", "rahmen")  # 판별하지 않는 구조물 (교량·터널이 넘지 않음)


def _fixed_ranges(structure_list):
    """본선에 놓인 U형·개착 박스·라멘 구간 [(시점, 종점)] — 교량·터널 연결·이동이 넘지 않는 벽"""
    out = []
    for key in _FIXED_KEYS:
        for row in structure_list.get(key) or []:
            rail = row[3] if len(row) > 3 else None
            if rail in (None, "") or int(float(rail)) == 0:
                out.append((float(row[1]), float(row[2])))
    return sorted(out)


def _crossings(s, v, level, rising):
    """v가 level을 지나는 측점 (rising=True: 아래→위)"""
    d = v - level
    if rising:
        idx = np.nonzero((d[:-1] < 0) & (d[1:] >= 0))[0]
    else:
        idx = np.nonzero((d[:-1] >= 0) & (d[1:] < 0))[0]
    t = d[idx] / (d[idx] - d[idx + 1])
    return s[idx] + t * (s[idx + 1] - s[idx])


def _round(x):
    return float(np.round(x))


class StructurePlacer:
    """구조물표를 종단 기준으로 보정하거나 새로 판별"""

    def __init__(self, spec, profile):
        self.spec = spec
        self.profile = profile
        self.changes = []

    def level(self, kind):
        return self.spec.bridge_fill if kind == "bridge" else self.spec.tunnel_cut

    def place(self, structure_list, keep=()):
        """설정 모드에 맞는 구조물표 {'bridge': [...], 'tunnel': [...]}

        keep: 옮기거나 합치지 않을 구조물 이름 (터널구간 세부 행이 있는 터널)"""
        self.changes = []
        self.keep = set(keep)
        structure_list = structure_list or {"bridge": [], "tunnel": []}
        self.fixed = _fixed_ranges(structure_list)
        if self.spec.mode == "adjust":
            out = self.adjust(structure_list)
        elif self.spec.mode == "auto":
            out = self.auto()
        else:
            out = {k: list(structure_list.get(k, [])) for k in ("bridge", "tunnel")}
        for key in _FIXED_KEYS:  # U형 구조물·개착 박스·라멘은 판별 대상이 아니므로 그대로 둠
            if structure_list.get(key):
                out[key] = list(structure_list[key])
        return out

    # ── adjust ──
    def _suitable(self, kind, station):
        v, lv = self.profile.at(kind, station), self.level(kind)
        return _SUITABLE_LO * lv <= v <= _SUITABLE_HI * lv

    def _move_end(self, kind, station, is_start, lo, hi):
        """끝점을 기준 높이 지점으로 옮김. 옮길 곳이 없으면 None

        시점은 측점이 커지면서 기준을 넘는(구조물 안쪽이 기준 이상인) 지점, 종점은 그 반대.
        """
        p, ms = self.profile, self.spec.max_shift
        c = _crossings(p.s, p.value(kind), self.level(kind), rising=is_start)
        c = c[(np.abs(c - station) <= ms) & (c >= lo) & (c <= hi)]
        if c.size == 0:
            return None
        return float(c[np.argmin(np.abs(c - station))])

    def _gap_qualifies(self, kind, a, b):
        """두 구조물 사이(a~b) 토공 전체가 구조물 기준 이상인지"""
        p = self.profile
        sel = (p.s > a) & (p.s < b)
        v = p.value(kind)[sel] if sel.any() else np.array([p.at(kind, (a + b) / 2)])
        return bool(v.min() >= self.level(kind))

    def _join(self, items):
        """이웃한 같은 종류 구조물 사이 토공이 모두 기준 이상이면 하나로 연결"""
        groups = []
        for kind, name, s, e in items:
            g = groups[-1] if groups else None
            # 이미 맞붙은 구조물(사이 토공 없음)은 구조물표가 일부러 나눈 것(복선 → 단선 터널 등)이라 합치지 않음
            # 사이에 U형·개착 박스·라멘이 있으면 합치지 않음
            keep = getattr(self, "keep", ())
            kept = g and (name in keep or g[4][-1][0] in keep)
            if g and not kept and g[0] == kind and s >= g[3] + _TOUCH_M and not self._fixed_between(g[3], s) \
                    and self._gap_qualifies(kind, g[3], s):
                g[3] = max(g[3], e)
                g[4].append((name, s, e))
            else:
                groups.append([kind, name, s, e, [(name, s, e)]])
        return groups

    def _fixed_between(self, a, b):
        return any(fs < b and fe > a for fs, fe in getattr(self, "fixed", ()))

    def _fixed_limits(self, s, e):
        """구조물 [s, e] 앞뒤로 가장 가까운 고정 구조물 끝/시작 (없으면 ±inf)"""
        lo = max((fe for fs, fe in getattr(self, "fixed", ()) if fe <= s + _TOUCH_M), default=-np.inf)
        hi = min((fs for fs, fe in getattr(self, "fixed", ()) if fs >= e - _TOUCH_M), default=np.inf)
        return lo, hi

    def adjust(self, structure_list):
        items = sorted(((k, n, float(s), float(e)) for k in ("bridge", "tunnel")
                        for n, s, e in structure_list.get(k, [])), key=lambda t: t[2])
        p = self.profile
        out = {"bridge": [], "tunnel": []}
        prev_end = -np.inf
        items = self._join(items)
        # 다른 구조물과 맞붙은 끝은 옮기지 않음 (옮기면 사이에 틈이나 겹침이 생김)
        edges = [x for fs, fe in self.fixed for x in (fs, fe)] + [x for g in items for x in (g[2], g[3])]
        for i, (kind, name, s0, e0, members) in enumerate(items):
            next_start = items[i + 1][2] if i + 1 < len(items) else np.inf
            flo, fhi = self._fixed_limits(s0, e0)
            lo, hi = max(prev_end, p.s[0], flo), min(next_start, p.s[-1], fhi)
            notes, moved = [], False
            if len(members) > 1:
                label = "성토고" if kind == "bridge" else "절토고"
                notes.append(f"{', '.join(m[0] for m in members[1:])} 연결 (사이 {label} {self.level(kind):g}m 이상)")
                moved = True
            new = []
            if name in getattr(self, "keep", ()):  # 세부 구간이 있는 터널은 구조물표 위치 그대로
                notes.append("터널구간 세부 행이 있어 그대로")
                new = [s0, e0]
            for st, is_start in (() if new else ((s0, True), (e0, False))):
                tag = "시점" if is_start else "종점"
                if self._suitable(kind, st):
                    new.append(st)
                    continue
                if sum(abs(x - st) < _TOUCH_M for x in edges) > 1:  # 자기 끝 + 맞붙은 구조물
                    notes.append(f"{tag} {st:g}: 다른 구조물과 맞붙어 그대로")
                    new.append(st)
                    continue
                # 시점은 종점 앞, 종점은 (옮긴) 시점 뒤로만
                a, b = (lo, e0) if is_start else (new[0], hi)
                m = self._move_end(kind, st, is_start, a, b)
                if m is None:
                    notes.append(f"{tag} {st:g} {self._height_text(kind, st)}: {self.spec.max_shift:g}m 이내 기준 지점 없음")
                    new.append(st)
                else:
                    notes.append(f"{tag} {st:g} {self._height_text(kind, st)} → {_round(m):g} ({m - st:+.0f}m)")
                    new.append(_round(m))
                    moved = True
            s1, e1 = new
            min_len = self.spec.min_bridge if kind == "bridge" else self.spec.min_tunnel
            if e1 - s1 < min(min_len, e0 - s0):
                notes.append(f"보정 후 길이 {e1 - s1:.0f}m가 너무 짧아 원래 위치 유지")
                s1, e1, moved = s0, e0, len(members) > 1
            warn = any("없음" in n or "유지" in n for n in notes)
            status = "이동" if moved else ("경고" if warn else "유지")
            if moved and warn:
                status = "이동(일부 경고)"
            self.changes.append(PlacementChange(kind, name, members[0][1], members[0][2], s1, e1, status,
                                                "; ".join(notes)))
            for m in members[1:]:
                self.changes.append(PlacementChange(kind, m[0], m[1], m[2], s1, e1, "연결", f"{name}에 연결"))
            out[kind].append((name, s1, e1))
            prev_end = max(prev_end, e1)
        return out

    def _height_text(self, kind, station):
        label = "성토고" if kind == "bridge" else "절토고"
        return f"{label} {self.profile.at(kind, station):.1f}m"

    # ── auto ──
    def _runs(self, kind):
        """기준 이상인 연속 구간 [(시작 인덱스, 끝 인덱스)] (끝 포함)"""
        mask = self.profile.value(kind) >= self.level(kind)
        d = np.diff(np.r_[0, mask.astype(np.int8), 0])
        return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1))

    def _edge(self, kind, i, j):
        """구간 [i, j]의 시/종점: 기준 높이를 지나는 곳을 보간"""
        p, lv = self.profile, self.level(kind)
        v, s = p.value(kind), p.s

        def cross(a, b):  # a: 밖, b: 안
            t = (lv - v[a]) / (v[b] - v[a])
            return s[a] + t * (s[b] - s[a])

        start = s[0] if i == 0 else cross(i - 1, i)
        end = s[-1] if j == len(s) - 1 else cross(j + 1, j)
        return start, end

    def auto(self):
        runs = {k: self._clip_fixed([self._edge(k, i, j) for i, j in self._runs(k)]) for k in ("bridge", "tunnel")}
        out = {}
        for kind in ("bridge", "tunnel"):
            other = runs["tunnel" if kind == "bridge" else "bridge"]
            merged = []
            for s, e in runs[kind]:
                if merged and s - merged[-1][1] < self.spec.merge_gap and \
                        not any(merged[-1][1] <= os_ and oe <= s for os_, oe in other) and \
                        not self._fixed_between(merged[-1][1], s):
                    merged[-1] = (merged[-1][0], e)
                else:
                    merged.append((s, e))
            min_len = self.spec.min_bridge if kind == "bridge" else self.spec.min_tunnel
            label = "Bridge" if kind == "bridge" else "Tunnel"
            out[kind] = []
            for s, e in merged:
                if e - s < min_len:
                    continue
                name = f"{label} {len(out[kind]) + 1}"
                s, e = _round(s), _round(e)
                out[kind].append((name, s, e))
                self.changes.append(PlacementChange(kind, name, np.nan, np.nan, s, e, "생성",
                                                    self._summary(kind, s, e)))
        return out

    def _clip_fixed(self, runs):
        """자동 판별 구간에서 U형·개착 박스·라멘 구간을 뺌"""
        for fs, fe in getattr(self, "fixed", ()):
            out = []
            for s, e in runs:
                if fe <= s or fs >= e:
                    out.append((s, e))
                    continue
                if fs > s:
                    out.append((s, fs))
                if fe < e:
                    out.append((fe, e))
            runs = out
        return runs

    def _summary(self, kind, s, e):
        p = self.profile
        sel = (p.s >= s) & (p.s <= e)
        peak = float(p.value(kind)[sel].max()) if sel.any() else self.level(kind)
        label = "최대 성토고" if kind == "bridge" else "최대 절토고"
        return f"길이 {e - s:.0f}m, {label} {peak:.1f}m"

    # ── 보고 ──
    def log(self, describe=True):
        if describe:
            logging.info(self.spec.describe())
        counts = {}
        for c in self.changes:
            counts[c.status] = counts.get(c.status, 0) + 1
            kind = "교량" if c.kind == "bridge" else "터널"
            if c.status == "생성":
                logging.info(f"  {kind} {c.name}: {c.new_start:.0f}~{c.new_end:.0f} ({c.note})")
            elif c.status != "유지":
                msg = (f"  {kind} {c.name}: {c.old_start:.0f}~{c.old_end:.0f} → "
                       f"{c.new_start:.0f}~{c.new_end:.0f} [{c.status}] {c.note}")
                (logging.warning if "경고" in c.status else logging.info)(msg)
        if counts:
            logging.info("구조물 위치 판별 결과: " + ", ".join(f"{k} {v}개" for k, v in counts.items()))

    def save_report(self, path):
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["종류", "이름", "기존 시점", "기존 종점", "시점", "종점", "길이", "상태", "비고"])
            for c in self.changes:
                w.writerow(["교량" if c.kind == "bridge" else "터널", c.name,
                            "" if np.isnan(c.old_start) else f"{c.old_start:.0f}",
                            "" if np.isnan(c.old_end) else f"{c.old_end:.0f}",
                            f"{c.new_start:.0f}", f"{c.new_end:.0f}", f"{c.new_end - c.new_start:.0f}",
                            c.status, c.note])
        return path
