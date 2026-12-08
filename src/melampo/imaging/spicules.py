"""Spicules and lobulation read from the image, as a radiologist looks for them, with the machine's precision
(29 November 2026).

**What a radiologist looks for.** A spiculated margin is made of two or more linear opacities that start at the
margin of the nodule and taper as their distance from it grows; the tapering tells them from stretched septa (NCIt
C157670, "Spiculated Nodule"). The corona radiata is a ring of fine linear spicules about 5 mm long reaching out
through a zone of relative lucency (Fraser & Paré, DICOM CID 6103). A strand that reaches the pleura is a pleural tag,
not a spicule; a vessel touching the nodule goes on beyond it and does not taper. Lobulation is the undulation of the
contour itself. The radiologist sees all this in the image, not in a contour: a spicule is outside the nodule.

**Why the contour alone fails.** ``imaging.margins`` reads the contour from the mask, and a mask drawn by hand on each
section (LIDC: the outline on the first pixel outside the nodule) has steps between the sections and a jagged edge
at the voxel: on 30 MSD cases it found 10-150 "spicules" on the expert contour and 0-3 on the smooth region of a
network (19 October 2026). A network's region, smooth, may also leave the true spicules out.

**What the machine adds.** From the centre of the lesion, a few thousand directions evenly spread on the sphere
(Fibonacci lattice). Along each, the image and the mask are sampled every quarter of a millimetre, between voxels:

1. *The body.* The surface of the region along each direction, between voxels (where the interpolated mask crosses
   0.5), is fitted with spherical harmonics up to a fixed degree (as polynomials of the direction, which span them): the smooth body. What is finer than that degree,
   the steps and the jagged edge of a hand contour, is not the body and is not read as a spicule.
2. *The strands.* Beyond the smooth body, how far the image stays on the lesion's side of a threshold between the
   lesion and the tissue around it (the tissue around measured on the image itself, in a shell 5-10 mm from the
   region, robustly: the median and the median absolute deviation). The transition of the edge (the partial volume)
   is the median of these lengths over all the directions, and a strand is what goes beyond it. A strand is read in
   the image whether the mask includes it or not: the same spicules on a hand contour and on a network's region.
3. *The spicules.* Neighbouring directions with a strand are one strand. A strand is a spicule when it is thin at its
   base but not thinner than the blur of the edge, tapers (its cross-section -- the excess over the tissue around, summed across it -- at three fifths of its
   length below the one at a fifth, away from its blurred end: the blur moves it between voxels but keeps it) and ends before the reach
   of the reading; one that goes on to the reach without tapering, or lies against the lesion as a long band, is a
   vessel, one that reaches the edge of the organ is a pleural tag. The vessels are told by their shape in the image,
   as a radiologist tells them: no atlas or mask of the vessels is needed.
4. *The lobulation.* The share of the body's undulation in the harmonics from degree 3 to the fitted degree (degree 2
   is the elongation and flatness of an ellipsoid, not a lobule), against the mean radius, with notches between
   the lobes in at least one plane (a polygon's outline turns only forward).
5. *The angles* (7 December 2026). The literature describes the benign intrapulmonary lymph node as round, oval or
   polygonal, often triangular or lentiform in one plane and oval in another (Radiology: Cardiothoracic Imaging
   2020, e190159), and readers judge it plane by plane. Spherical harmonics are smooth and cut a corner off, and
   the mask's steps are not the lesion's corners, so the angles are traced on the image: in the axial, coronal and
   sagittal planes through the centre, the outline where the image crosses halfway between the lesion and the
   tissue around, smoothed at the image's own scale; a corner is a short stretch that turns much more than a
   circle of the same perimeter (the ends of an ellipse do not). Polygonal with three corners or more in a plane,
   angular with two, rounded otherwise.

The category: spiculated with two spicules or more (the NCIt definition), else lobulated when the lobulation reaches
its threshold, else smooth with no spicule, else irregular. Everything measured is kept. The thresholds below are
**starting values to be chosen on the LIDC-IDRI 'misura' group of the patients outside the pilot release and verified
on its 'verifica' group** (``data/imaging/attribute_measures.json``, attribute ``spicules``); none has a source yet,
and until the attribute qualifies this reading never contradicts a report.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .density import spacing_zyx

DIRECTIONS = 8000            # directions on the sphere (Fibonacci lattice): a 1 mm spicule base on a 10 mm
                             # nodule covers about 20 of them
STEP_MM = 0.25               # sampling step along a direction, between voxels
REACH_MM = 15.0              # how far beyond the body a strand is followed (three times a corona radiata spicule)
SHELL_MM = (5.0, 10.0)       # the tissue around: a shell at this distance from the region
DEGREE = 8                   # spherical harmonics of the smooth body
# starting values, to be chosen on LIDC-IDRI 'misura' (non-pilot patients) and verified on 'verifica'
NOISE_K = 3.0                # the threshold: this many robust deviations from the tissue around, towards the lesion
MIN_STRAND_MM = 2.0          # a strand: this much beyond the transition of the edge
MAX_BASE_MM = 3.0            # a spicule is thin at its base
TAPERS_BELOW = 1.0           # its cross-section at 3/5 of its length below this share of the one at 1/5
LOBULATED = 0.05             # the lobulation (relative undulation, degrees 3..DEGREE) of a lobulated contour
MIN_RADIUS_MM = 2.5          # below this mean radius the margin is not judged (a few voxels)
# the outline in the three planes (7 December 2026): the angles of a polygonal, triangular or lentiform nodule
PLANE_BAND_DEG = 2.0         # the directions within this angle of a plane trace the lesion's section in it
CORNER_WINDOW_MM = 2.0       # a corner: the outline turns within this arc length...
CORNER_OVER_CIRCLE = 4.0     # ...this many times more than a circle of the same perimeter turns (an ellipse's
                             # ends, 10 by 6 mm, turn 2.3 times as much: not corners)


@dataclass(frozen=True)
class Strand:
    length_mm: float
    base_width_mm: float
    taper: float               # cross-section at 3/5 of the length over the one at 1/5 (below 1: it tapers)
    kind: str                  # spicule / vessel / pleural_tag / not_tapering / broad / fragment
    # what the kind was decided on (8 December 2026), kept so that the rules can be chosen on LIDC 'misura'
    continues: bool = False    # runs to the end of the reading or of the volume
    lying: bool = False        # a long band of directions with a short reach
    reaches_edge: bool = False # reaches the edge of the organ
    span_mm: float = 0.0       # the width of its band of directions on the body


@dataclass
class SpiculeProfile:
    status: str                                   # read / not_judged / no_background
    category: str = ""                            # spiculated / lobulated / smooth / irregular ("" not judged)
    spicules: int = 0
    mean_radius_mm: float | None = None
    edge_transition_mm: float | None = None       # the median length of the edge's transition (partial volume)
    background: float | None = None               # the tissue around (HU on CT)
    threshold: float | None = None
    lobulation: float | None = None
    roughness: float | None = None                # what the body fit leaves out (steps, jagged edge), relative
    strands: list[dict[str, Any]] = field(default_factory=list)
    vessels: int = 0
    pleural_tags: int = 0
    # the outline of the section in the axial, coronal and sagittal planes, traced on the image (7 December 2026):
    # the corners (convex angles) in each plane and the outline -- polygonal (three corners or more in a plane),
    # angular (two: a lentiform or spindle section), rounded
    corners: dict[str, int] = field(default_factory=dict)
    outline: str = ""
    reason: str = ""
    notched: bool = False                         # notches between lobes in at least one plane (8 December 2026)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def fibonacci_sphere(n: int = DIRECTIONS) -> np.ndarray:
    """``n`` unit vectors (z, y, x) evenly spread on the sphere."""
    i = np.arange(n) + 0.5
    polar = np.arccos(1 - 2 * i / n)
    azimuth = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(polar), np.sin(polar) * np.sin(azimuth), np.sin(polar) * np.cos(azimuth)], axis=1)


def _polynomials(dirs: np.ndarray, degree: int) -> np.ndarray:
    """The monomials z^a y^b x^c with a + b + c <= ``degree`` at the directions: on the sphere they span the same
    functions as the spherical harmonics up to that degree (numpy only)."""
    z, y, x = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    cols = [z ** a * y ** b * x ** c for a in range(degree + 1) for b in range(degree + 1 - a)
            for c in range(degree + 1 - a - b)]
    return np.stack(cols, axis=1)


def _fit(dirs: np.ndarray, values: np.ndarray, degree: int) -> np.ndarray:
    basis = _polynomials(dirs, degree)
    coef, *_ = np.linalg.lstsq(basis, values, rcond=None)
    return basis @ coef


def _sample(volume: np.ndarray, points_vox: np.ndarray, cval: float) -> np.ndarray:
    """Trilinear interpolation of ``volume`` at voxel coordinates (numpy only); ``cval`` outside the volume."""
    shape = np.array(volume.shape)
    p = points_vox.reshape(-1, 3)
    out = np.full(len(p), cval, dtype=float)
    ok = ((p >= 0) & (p <= shape - 1)).all(1)
    q = p[ok]
    base = np.minimum(np.floor(q).astype(int), shape - 2)
    base = np.maximum(base, 0)
    f = q - base
    acc = np.zeros(len(q))
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                w = ((f[:, 0] if dz else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1])
                     * (f[:, 2] if dx else 1 - f[:, 2]))
                idx = np.minimum(base + np.array([dz, dy, dx]), shape - 1)
                acc += w * volume[idx[:, 0], idx[:, 1], idx[:, 2]]
    out[ok] = acc
    return out.reshape(points_vox.shape[:-1])


def _neighbours(dirs: np.ndarray, k: int = 6, block: int = 500) -> np.ndarray:
    out = np.empty((len(dirs), k), dtype=int)
    for at in range(0, len(dirs), block):
        dots = dirs[at:at + block] @ dirs.T
        dots[np.arange(len(dots)), np.arange(at, at + len(dots))] = -2
        part = np.argpartition(-dots, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(dots, part, 1), axis=1)
        out[at:at + block] = np.take_along_axis(part, order, 1)
    return out


def _groups(candidates: np.ndarray, neighbours: np.ndarray) -> list[list[int]]:
    seen, out = set(), []
    for start in np.flatnonzero(candidates):
        if start in seen:
            continue
        group, todo = [], [int(start)]
        seen.add(int(start))
        while todo:
            i = todo.pop()
            group.append(i)
            for j in neighbours[i]:
                if candidates[j] and int(j) not in seen:
                    seen.add(int(j))
                    todo.append(int(j))
        out.append(group)
    return out


def _corners_in_plane(dirs: np.ndarray, radius: np.ndarray, normal: np.ndarray, sigma_mm: float
                      ) -> tuple[int, int]:
    """The convex corners of the lesion's section in the plane through its centre with this ``normal``: the
    directions near the plane trace the outline; along it, resampled every quarter of a millimetre and smoothed at
    the image's own scale, a corner is a stretch of ``CORNER_WINDOW_MM`` that turns ``CORNER_OVER_CIRCLE`` times
    more than a circle of the same perimeter; a notch, one that turns back (concave) as much as a circle turns
    forward twice over. The corners and the notches; (-1, -1) when the section cannot be traced."""
    near = np.abs(dirs @ normal) < np.sin(np.radians(PLANE_BAND_DEG))
    if near.sum() < 24 or not np.isfinite(radius[near]).all():
        return -1, -1
    u = np.cross(normal, [1.0, 0.0, 0.0] if abs(normal[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    d = dirs[near]
    angle = np.arctan2(d @ v, d @ u)
    order = np.argsort(angle)
    pts = np.stack([np.cos(angle[order]), np.sin(angle[order])], 1) * radius[near][order, None]
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    perimeter = float(arc[-1])
    if perimeter <= 0:
        return -1, -1
    s = np.arange(0.0, perimeter, STEP_MM)
    xy = np.stack([np.interp(s, arc, closed[:, 0]), np.interp(s, arc, closed[:, 1])], 1)
    # smoothing at the image's scale, around the closed outline
    k = np.arange(-int(3 * sigma_mm / STEP_MM) - 1, int(3 * sigma_mm / STEP_MM) + 2) * STEP_MM
    w = np.exp(-0.5 * (k / max(sigma_mm, STEP_MM)) ** 2)
    w /= w.sum()
    pad = len(k) // 2
    xy = np.stack([np.convolve(np.concatenate([c[-pad:], c, c[:pad]]), w, "valid") for c in xy.T], 1)
    tangent = np.roll(xy, -1, 0) - xy
    heading = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
    turn = np.diff(np.concatenate([heading, heading[:1] + 2 * np.pi * np.sign(heading[-1] - heading[0] or 1)]))
    window = max(int(CORNER_WINDOW_MM / STEP_MM), 1)
    turned = np.convolve(np.concatenate([turn, turn[:window]]), np.ones(window), "valid")[: len(turn)]
    circle = 2 * np.pi * CORNER_WINDOW_MM / perimeter
    sharp = turned > CORNER_OVER_CIRCLE * circle
    back = turned < -2 * circle
    # each run of sharp (or of concave) windows around the outline is one corner (one notch)
    corners = int(np.sum(sharp & ~np.roll(sharp, 1))) if not sharp.all() else 0
    notches = int(np.sum(back & ~np.roll(back, 1))) if not back.all() else 0
    return corners, notches


def spicule_profile(image: np.ndarray, region: np.ndarray, affine, organ_mask: np.ndarray | None = None,
                    directions: int = DIRECTIONS) -> SpiculeProfile:
    """Spicules and lobulation of the lesion ``region`` read on ``image`` (``spicules`` module docstring). Numpy
    only: scipy is not a dependency of Melampo."""
    region = np.asarray(region, dtype=bool)
    if not region.any():
        return SpiculeProfile("not_judged", reason="empty_region")
    sp = spacing_zyx(affine)
    # only what the reading reaches: the lesion, the shell around it and the reach of a strand
    idx = np.argwhere(region)
    pad = np.ceil((max(SHELL_MM[1], 0) + REACH_MM + 2 * STEP_MM) / sp).astype(int) + 2
    lo, hi = np.maximum(idx.min(0) - pad, 0), np.minimum(idx.max(0) + pad + 1, region.shape)
    box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    region = region[box]
    image = np.asarray(image, dtype=float)[box]
    organ_mask = np.asarray(organ_mask, dtype=bool)[box] if organ_mask is not None else None
    centre = np.argwhere(region).mean(0)
    dirs = fibonacci_sphere(directions)
    extent = float(np.linalg.norm((np.argwhere(region).max(0) - np.argwhere(region).min(0) + 1) * sp))
    t = np.arange(0.0, extent + REACH_MM + STEP_MM, STEP_MM)
    points = centre + (t[None, :, None] * dirs[:, None, :]) / sp            # (direction, step, zyx) in voxels
    inside = _sample(region.astype(float), points, 0.0)
    values = _sample(image, points, np.nan)
    organ = _sample(np.asarray(organ_mask, dtype=float), points, 0.0) if organ_mask is not None else None

    # 1. the surface between voxels, then the smooth body
    below = inside < 0.5
    first = np.where(below.any(1), below.argmax(1), len(t) - 1)
    k = np.clip(first, 1, len(t) - 1)
    a, b = inside[np.arange(len(dirs)), k - 1], inside[np.arange(len(dirs)), k]
    frac = np.where(a > b, (a - 0.5) / np.maximum(a - b, 1e-9), 0.0)
    surface = t[k - 1] + np.clip(frac, 0, 1) * STEP_MM
    mean_radius = float(surface.mean())
    if mean_radius < MIN_RADIUS_MM:
        return SpiculeProfile("not_judged", mean_radius_mm=round(mean_radius, 2), reason="too_small")
    body = _fit(dirs, surface, DEGREE)
    lobulation = float(np.sqrt(np.mean((body - _fit(dirs, surface, 2)) ** 2)) / mean_radius)
    roughness = float(np.sqrt(np.mean((surface - body) ** 2)) / mean_radius)

    # the tissue around, measured on the image: along every direction, 5-10 mm beyond the body (inside the organ
    # when known)
    beyond_body = t[None, :] - body[:, None]
    shell = (beyond_body >= SHELL_MM[0]) & (beyond_body <= SHELL_MM[1]) & ~np.isnan(values)
    if organ is not None:
        shell &= organ >= 0.5
    if shell.sum() < 50:
        return SpiculeProfile("no_background", mean_radius_mm=round(mean_radius, 2), reason="no_tissue_around")
    around = values[shell]
    background = float(np.median(around))
    spread = float(1.4826 * np.median(np.abs(around - background))) or 1.0
    lesion = float(np.median(image[region]))
    sign = 1.0 if lesion >= background else -1.0
    threshold = background + sign * min(NOISE_K * spread, abs(lesion - background) / 2)
    values = np.where(np.isnan(values), background, values)

    # the outline traced on the image, not on the mask: along each direction, where the image first crosses
    # halfway between the lesion and the tissue around (between voxels); its corners in the three planes
    half = (lesion + background) / 2
    beyond_half = sign * (values - half) < 0
    cross = np.where(beyond_half.any(1), beyond_half.argmax(1), len(t) - 1)
    j = np.clip(cross, 1, len(t) - 1)
    va, vb = values[np.arange(len(dirs)), j - 1], values[np.arange(len(dirs)), j]
    frac = np.where(va != vb, (va - half) / np.where(va != vb, va - vb, 1.0), 0.0)
    edge_radius = t[j - 1] + np.clip(frac, 0, 1) * STEP_MM
    sigma = float(max(sp)) / 2
    traced = {name: _corners_in_plane(dirs, edge_radius, np.array(n, float), sigma)
              for name, n in (("axial", (1, 0, 0)), ("coronal", (0, 1, 0)), ("sagittal", (0, 0, 1)))}
    corners = {name: c for name, (c, _) in traced.items()}
    notched = any(n > 0 for _, n in traced.values())
    most = max(corners.values())
    outline = "polygonal" if most >= 3 else ("angular" if most == 2 else ("rounded" if most >= 0 else ""))

    # 2. the strands beyond the smooth body, on the image
    start = np.clip(np.searchsorted(t, body), 0, len(t) - 1)
    lengths = np.zeros(len(dirs))
    reaches_edge = np.zeros(len(dirs), dtype=bool)
    goes_on = np.zeros(len(dirs), dtype=bool)          # the strand runs to the end of the reading or of the volume
    off = ((points < 0) | (points > np.array(region.shape) - 1)).any(-1)
    for i, s0 in enumerate(start):
        on = sign * (values[i, s0:] - threshold) > 0
        run = int(np.argmin(on)) if not on.all() else len(on)
        lengths[i] = run * STEP_MM
        goes_on[i] = s0 + run >= len(t) or bool(off[i, s0 + run])
        if organ is not None and run:
            reaches_edge[i] = bool((organ[i, s0:s0 + run + 1] < 0.5).any())
    transition = float(np.median(lengths))
    beyond = lengths - transition
    candidates = beyond >= MIN_STRAND_MM

    # 3. neighbouring directions are one strand; which strands are spicules
    solid_angle = 4 * np.pi / len(dirs)
    strands, spicules, vessels, tags = [], 0, 0, 0
    neighbours = _neighbours(dirs)
    for group in _groups(candidates, neighbours):
        g = np.array(group)
        length = float(beyond[g].max())
        radius = float(body[g].mean())

        def width(at: float, g=g, radius=radius) -> float:
            n = int((beyond[g] >= at).sum())
            return 2 * np.sqrt(n * solid_angle / np.pi) * (radius + transition + at)

        base = width(MIN_STRAND_MM * 0.5)
        # the tapering from the strand's cross-section: the excess over the tissue around, summed over its directions
        # and two rings of neighbours, times the area each covers at that distance; the blur of the image moves it
        # between directions but keeps it, so a thin spicule fading into the voxels still shows as tapering
        ring = set(group)
        for _ in range(2):
            ring |= {int(j) for i in ring for j in neighbours[i]}
        ring_idx = np.array(sorted(ring))

        def mass(at: float, ring_idx=ring_idx, radius=radius) -> float:
            steps = np.clip(start[ring_idx] + round(at / STEP_MM), 0, len(t) - 1)
            excess = np.clip(sign * (values[ring_idx, steps] - background), 0, None)
            return float(excess.sum() * solid_angle * (radius + at) ** 2)

        # from the body, at a fifth and at three fifths of the strand: away from its blurred end, where a strand of
        # constant section (a stretched septum, a vessel) fades as a spicule does
        reach = transition + length
        taper = mass(0.6 * reach) / max(mass(0.2 * reach), 1e-9)
        # a strand that runs to the end of the reading goes on: a vessel unless it tapers; a long band of directions
        # with a short reach is a vessel lying against the lesion
        continues = bool(goes_on[g].any())
        span = float(np.arccos(np.clip((dirs[g] @ dirs[g].mean(0) / np.linalg.norm(dirs[g].mean(0))).min(), -1, 1))) \
            * 2 * (radius + transition)
        lying = span > 2.5 * max(base := width(MIN_STRAND_MM * 0.5), 1e-9) and length < span
        if reaches_edge[g].any():          # it reaches the edge of the organ (the pleura): a tag, whatever follows
            kind = "pleural_tag"
            tags += 1
        elif (continues and taper >= TAPERS_BELOW) or lying:
            kind = "vessel"
            vessels += 1
        elif taper >= TAPERS_BELOW:
            kind = "not_tapering"           # a stretched septum: linear, of constant section (NCIt)
        elif base > MAX_BASE_MM:
            kind = "broad"
        elif base < transition:
            # thinner than the image's own blur at the edge (the transition measured on this lesion): noise, not a
            # structure the scanner resolved
            kind = "fragment"
        else:
            kind = "spicule"
            spicules += 1
        strands.append(asdict(Strand(round(length, 2), round(base, 2), round(taper, 3), kind, continues, bool(lying),
                                     bool(reaches_edge[g].any()), round(span, 2))))

    if spicules >= 2:
        category = "spiculated"
    elif lobulation >= LOBULATED and notched:
        # an undulating contour has notches between its lobes; a polygon's body turns only forward
        category = "lobulated"
    elif spicules == 0:
        category = "smooth"
    else:
        category = "irregular"
    return SpiculeProfile("read", category, spicules, round(mean_radius, 2), round(transition, 2), round(background, 1),
                          round(threshold, 1), round(lobulation, 4), round(roughness, 4), strands, vessels, tags,
                          corners, outline, notched=notched)


__all__ = ["SpiculeProfile", "Strand", "fibonacci_sphere", "spicule_profile"]
