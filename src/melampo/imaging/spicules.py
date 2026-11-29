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
   0.5), is fitted with spherical harmonics up to a fixed degree: the smooth body. What is finer than that degree,
   the steps and the jagged edge of a hand contour, is not the body and is not read as a spicule.
2. *The strands.* Beyond the smooth body, how far the image stays on the lesion's side of a threshold between the
   lesion and the tissue around it (the tissue around measured on the image itself, in a shell 5-10 mm from the
   region, robustly: the median and the median absolute deviation). The transition of the edge (the partial volume)
   is the median of these lengths over all the directions, and a strand is what goes beyond it. A strand is read in
   the image whether the mask includes it or not: the same spicules on a hand contour and on a network's region.
3. *The spicules.* Neighbouring directions with a strand are one strand. A strand is a spicule when it is thin at its
   base, tapers (its cross-section -- the excess over the tissue around, summed across it -- at three fifths of its
   length below the one at a fifth, away from its blurred end: the blur moves it between voxels but keeps it) and ends before the reach
   of the reading; one that goes on to the reach without tapering is a vessel (or, with a vessel mask, one that runs
   inside it), one that reaches the edge of the organ is a pleural tag.
4. *The lobulation.* The share of the body's undulation in the harmonics from degree 3 to the fitted degree (degree 2
   is the elongation and flatness of an ellipsoid, not a lobule), against the mean radius.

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


@dataclass(frozen=True)
class Strand:
    length_mm: float
    base_width_mm: float
    taper: float               # cross-section at 3/5 of the length over the one at 1/5 (below 1: it tapers)
    kind: str                  # spicule / vessel / pleural_tag / not_tapering / broad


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
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def fibonacci_sphere(n: int = DIRECTIONS) -> np.ndarray:
    """``n`` unit vectors (z, y, x) evenly spread on the sphere."""
    i = np.arange(n) + 0.5
    polar = np.arccos(1 - 2 * i / n)
    azimuth = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(polar), np.sin(polar) * np.sin(azimuth), np.sin(polar) * np.cos(azimuth)], axis=1)


def _real_harmonics(dirs: np.ndarray, degree: int) -> tuple[np.ndarray, np.ndarray]:
    """The real spherical harmonics up to ``degree`` at ``dirs``, and the degree of each column."""
    from scipy.special import sph_harm_y

    polar = np.arccos(np.clip(dirs[:, 0], -1, 1))
    azimuth = np.arctan2(dirs[:, 1], dirs[:, 2])
    cols, degrees = [], []
    for n in range(degree + 1):
        for m in range(-n, n + 1):
            y = sph_harm_y(n, abs(m), polar, azimuth)
            cols.append(np.sqrt(2) * (y.imag if m < 0 else y.real) if m else y.real)
            degrees.append(n)
    return np.stack(cols, axis=1), np.array(degrees)


def _sample(volume: np.ndarray, points_vox: np.ndarray, cval: float) -> np.ndarray:
    from scipy.ndimage import map_coordinates

    shape = points_vox.shape[:-1]
    flat = points_vox.reshape(-1, 3).T
    return map_coordinates(volume, flat, order=1, mode="constant", cval=cval).reshape(shape)


def _neighbours(dirs: np.ndarray, k: int = 6) -> np.ndarray:
    from scipy.spatial import cKDTree

    return cKDTree(dirs).query(dirs, k=k + 1)[1][:, 1:]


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


def spicule_profile(image: np.ndarray, region: np.ndarray, affine, organ_mask: np.ndarray | None = None,
                    vessel_mask: np.ndarray | None = None, directions: int = DIRECTIONS) -> SpiculeProfile:
    """Spicules and lobulation of the lesion ``region`` read on ``image`` (``spicules`` module docstring)."""
    from scipy.ndimage import distance_transform_edt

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
    vessel_mask = np.asarray(vessel_mask, dtype=bool)[box] if vessel_mask is not None else None
    # the tissue around, measured on the image: a shell 5-10 mm from the region (inside the organ when known)
    outside = distance_transform_edt(~region, sampling=sp)
    shell = (outside >= SHELL_MM[0]) & (outside <= SHELL_MM[1])
    if organ_mask is not None:
        shell &= np.asarray(organ_mask, dtype=bool)
    if shell.sum() < 50:
        return SpiculeProfile("no_background", reason="no_tissue_around")
    around = image[shell]
    background = float(np.median(around))
    spread = float(1.4826 * np.median(np.abs(around - background))) or 1.0
    lesion = float(np.median(image[region]))
    sign = 1.0 if lesion >= background else -1.0
    threshold = background + sign * min(NOISE_K * spread, abs(lesion - background) / 2)

    centre = np.argwhere(region).mean(0)
    dirs = fibonacci_sphere(directions)
    extent = float(np.linalg.norm((np.argwhere(region).max(0) - np.argwhere(region).min(0) + 1) * sp))
    t = np.arange(0.0, extent + REACH_MM + STEP_MM, STEP_MM)
    points = centre + (t[None, :, None] * dirs[:, None, :]) / sp            # (direction, step, zyx) in voxels
    inside = _sample(region.astype(float), points, 0.0)
    values = _sample(image, points, background)
    organ = _sample(np.asarray(organ_mask, dtype=float), points, 0.0) if organ_mask is not None else None
    vessel = _sample(np.asarray(vessel_mask, dtype=float), points, 0.0) if vessel_mask is not None else None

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
    basis, degrees = _real_harmonics(dirs, DEGREE)
    coef, *_ = np.linalg.lstsq(basis, surface, rcond=None)
    body = basis @ coef
    lobulation = float(np.sqrt(np.mean((basis[:, degrees >= 3] @ coef[degrees >= 3]) ** 2)) / mean_radius)
    roughness = float(np.sqrt(np.mean((surface - body) ** 2)) / mean_radius)

    # 2. the strands beyond the smooth body, on the image
    start = np.clip(np.searchsorted(t, body), 0, len(t) - 1)
    lengths = np.zeros(len(dirs))
    reaches_edge = np.zeros(len(dirs), dtype=bool)
    in_vessel = np.zeros(len(dirs))
    goes_on = np.zeros(len(dirs), dtype=bool)          # the strand runs to the end of the reading or of the volume
    off = ((points < 0) | (points > np.array(region.shape) - 1)).any(-1)
    for i, s0 in enumerate(start):
        on = sign * (values[i, s0:] - threshold) > 0
        run = int(np.argmin(on)) if not on.all() else len(on)
        lengths[i] = run * STEP_MM
        goes_on[i] = s0 + run >= len(t) or bool(off[i, s0 + run])
        if organ is not None and run:
            reaches_edge[i] = bool((organ[i, s0:s0 + run + 1] < 0.5).any())
        if vessel is not None and run:
            in_vessel[i] = float((vessel[i, s0:s0 + run] >= 0.5).mean())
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
        if vessel is not None and float(in_vessel[g].mean()) >= 0.5:
            kind = "vessel"
            vessels += 1
        elif reaches_edge[g].any():          # it reaches the edge of the organ (the pleura): a tag, whatever follows
            kind = "pleural_tag"
            tags += 1
        elif (continues and taper >= TAPERS_BELOW) or lying:
            kind = "vessel"
            vessels += 1
        elif taper >= TAPERS_BELOW:
            kind = "not_tapering"           # a stretched septum: linear, of constant section (NCIt)
        elif base > MAX_BASE_MM:
            kind = "broad"
        else:
            kind = "spicule"
            spicules += 1
        strands.append(asdict(Strand(round(length, 2), round(base, 2), round(taper, 3), kind)))

    if spicules >= 2:
        category = "spiculated"
    elif lobulation >= LOBULATED:
        category = "lobulated"
    elif spicules == 0:
        category = "smooth"
    else:
        category = "irregular"
    return SpiculeProfile("read", category, spicules, round(mean_radius, 2), round(transition, 2), round(background, 1),
                          round(threshold, 1), round(lobulation, 4), round(roughness, 4), strands, vessels, tags)


__all__ = ["SpiculeProfile", "Strand", "fibonacci_sphere", "spicule_profile"]
