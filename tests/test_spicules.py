"""Spicules and lobulation read from the image (29 November 2026): the same spicules on a network's smooth region
and on a hand contour, no spicule from the steps of a hand contour, tapering strands apart from vessels, stretched
septa and pleural tags, lobulation from the body's harmonics. Synthetic phantoms; the thresholds are chosen on
LIDC-IDRI."""

import numpy as np

from melampo.imaging.spicules import fibonacci_sphere, spicule_profile

SP = (1.25, 0.7, 0.7)
AFF = np.diag([SP[2], SP[1], SP[0], 1.0])
SHAPE = (40, 80, 80)
ZYX = np.stack(np.indices(SHAPE).astype(float), -1) * np.array(SP)
CENTRE = np.array(SHAPE) / 2 * np.array(SP)
P = ZYX - CENTRE
R = np.linalg.norm(P, axis=-1)
SPHERE = R <= 8


def _lung():
    return np.full(SHAPE, -850.0)


def _strand(img, direction, length, radius=1.0, tapers=True):
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    along = P @ d
    perp = np.linalg.norm(P - along[..., None] * d, axis=-1)
    s = along - 8.0
    width = radius * (1 - np.clip(s, 0, length) / length) if tapers else radius
    img[(s >= -1) & (s <= length) & (perp <= width)] = -50


def _blur(img, sigma_mm=0.6):
    """The scanner's blur, a Gaussian of 0.6 mm (numpy only: scipy is not a dependency)."""
    out = img.copy()
    for axis, mm in enumerate(SP):
        s = sigma_mm / mm
        x = np.arange(-int(3 * s) - 1, int(3 * s) + 2)
        k = np.exp(-0.5 * (x / s) ** 2)
        k /= k.sum()
        pad = [(0, 0)] * 3
        pad[axis] = (len(x) // 2, len(x) // 2)
        padded = np.pad(out, pad, mode="edge")
        out = np.apply_along_axis(lambda v, k=k: np.convolve(v, k, mode="valid"), axis, padded)
    return out


def _seen(img, seed=0):
    return _blur(img) + np.random.default_rng(seed).normal(0, 20, SHAPE)


SIX = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, -1, 1), (-1, 1, 0), (0, -1, -1)]


def test_the_directions_cover_the_sphere():
    d = fibonacci_sphere(500)
    assert np.allclose(np.linalg.norm(d, axis=1), 1) and np.abs(d.mean(0)).max() < 0.01


def _dilate(mask, iterations=1):
    out = mask.copy()
    for _ in range(iterations):
        grown = out.copy()
        for axis in range(out.ndim):
            grown |= np.roll(out, 1, axis) | np.roll(out, -1, axis)
        out = grown
    return out


def test_a_smooth_nodule_has_no_spicule_even_on_a_jagged_hand_contour():
    img = _lung()
    img[SPHERE] = 0
    img = _seen(img)
    smooth = spicule_profile(img, SPHERE, AFF)
    assert smooth.status == "read" and smooth.category == "smooth" and smooth.spicules == 0
    # a contour drawn section by section: some sections a voxel or two wider, a jagged edge
    rng = np.random.default_rng(1)
    hand = SPHERE.copy()
    for z in range(SHAPE[0]):
        if rng.random() < 0.5:
            hand[z] = _dilate(SPHERE[z], iterations=int(rng.integers(1, 3)))
    hand |= (_dilate(hand) & ~hand) & (rng.random(SHAPE) < 0.4)
    jagged = spicule_profile(img, hand, AFF)
    assert jagged.category == "smooth" and jagged.spicules == 0
    assert jagged.roughness > smooth.roughness                  # the steps are measured, and kept apart


def test_the_same_spicules_on_a_networks_region_and_on_a_hand_contour():
    img = _lung()
    img[SPHERE] = 0
    for d in SIX:
        _strand(img, d, 6.0)
    img = _seen(img)
    network = spicule_profile(img, SPHERE, AFF)                 # the smooth body only: the spicules left out
    hand = spicule_profile(img, SPHERE | (img > -400), AFF)     # the spicules drawn in
    assert network.category == hand.category == "spiculated"
    assert network.spicules == hand.spicules == 6
    assert all(s["taper"] < 1 for s in network.strands)


def test_a_vessel_a_stretched_septum_and_a_pleural_tag_are_not_spicules():
    img = _lung()
    img[SPHERE] = 0
    _strand(img, (0, 1, 1), 60, tapers=False)                   # a vessel going on beyond the reading
    _strand(img, (0, -1, 0), 6, tapers=False)                   # a septum: linear, constant section
    _strand(img, (0, 0, -1), 6)                                 # one spicule
    out = spicule_profile(_seen(img), SPHERE, AFF)
    kinds = sorted(s["kind"] for s in out.strands)
    assert kinds == ["not_tapering", "spicule", "vessel"] and out.spicules == 1 and out.vessels == 1
    assert out.category == "irregular"                          # one spicule is not a spiculated margin (NCIt: two)
    lung = P[..., 1] < 13
    img = _lung()
    img[SPHERE] = 0
    img[~lung] = 40
    _strand(img, (0, 1, 0), 6, tapers=False)
    tag = spicule_profile(_seen(img), SPHERE, AFF, organ_mask=lung)
    assert tag.pleural_tags == 1 and tag.spicules == 0 and tag.category == "smooth"


def test_lobulation_from_the_harmonics_of_the_body():
    body = SPHERE.copy()
    for d in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, -1, 0), (-1, 0, -1)]:
        d = np.asarray(d, float) / np.linalg.norm(d)
        body |= np.linalg.norm(ZYX - (CENTRE + 7 * d), axis=-1) <= 4.0
    img = _lung()
    img[body] = 0
    lobulated = spicule_profile(_seen(img), body, AFF)
    assert lobulated.category == "lobulated" and lobulated.spicules == 0 and lobulated.lobulation > 0.05
    # an ellipsoid is elongated, not lobulated: degree 2 is not counted
    ellipsoid = (P[..., 0] / 10) ** 2 + (P[..., 1] / 6) ** 2 + (P[..., 2] / 6) ** 2 <= 1
    img = _lung()
    img[ellipsoid] = 0
    assert spicule_profile(_seen(img), ellipsoid, AFF).category == "smooth"


def test_what_cannot_be_judged():
    img = _lung()
    tiny = R <= 1.5
    img[tiny] = 0
    assert spicule_profile(img, tiny, AFF).reason == "too_small"
    assert spicule_profile(img, np.zeros(SHAPE, bool), AFF).status == "not_judged"
    assert spicule_profile(img, SPHERE, AFF, organ_mask=np.zeros(SHAPE, bool)).status == "no_background"
    # a lesion darker than the tissue around (a hypodense lesion in the liver): the strands are read the other way
    liver = np.full(SHAPE, 60.0)
    liver[SPHERE] = -10
    for d in SIX[:3]:
        _strand(liver, d, 6.0)
        liver[liver == -50] = -10
    assert spicule_profile(_seen(liver), SPHERE, AFF).category == "spiculated"


def _triangle():
    """A triangular prism: a triangle in the axial plane, as a lymph node flattened against a fissure."""
    y, x = P[..., 1], P[..., 2]
    tri = np.abs(P[..., 0]) <= 5
    for deg in (90, 210, 330):
        a = np.radians(deg)
        tri &= (y * np.sin(a) + x * np.cos(a)) <= 4.5
    return tri


def test_the_angles_of_the_outline_traced_on_the_image():
    for body, outline in ((SPHERE, "rounded"), ((P[..., 0] / 10) ** 2 + (P[..., 1] / 6) ** 2 + (P[..., 2] / 6) ** 2 <= 1,
                                                 "rounded"), (_triangle(), "polygonal")):
        img = _lung()
        img[body] = 0
        out = spicule_profile(_seen(img), body, AFF)
        assert out.outline == outline, (outline, out.corners)
    tri = _triangle()
    img = _lung()
    img[tri] = 0
    out = spicule_profile(_seen(img), tri, AFF)
    assert out.corners["axial"] == 3 and out.category == "smooth"       # a polygon is not lobulated: no notches
    # the corners come from the image, not from the mask: the same on a mask grown by a voxel
    assert spicule_profile(_seen(img), _dilate(tri), AFF).corners["axial"] == 3
