"""Density time series (10 blocks) and CHILL+ ice fraction (O sites, final frame) of the AA supercooled liquids."""
import sys
import numpy as onp
from scipy.spatial import cKDTree

def chillplus(pos, box, r_nb=0.35):          # same rules as cg_model_m3md/train_multistate_m3md.chillplus_classes
    pos = onp.mod(pos, box); tree = cKDTree(pos, boxsize=box)
    dist, idx = tree.query(pos, k=5, distance_upper_bound=r_nb); dist, idx = dist[:, 1:], idx[:, 1:]
    valid = onp.isfinite(dist); idx = onp.where(valid, idx, 0)
    vec = pos[idx] - pos[:, None]; vec -= box * onp.round(vec / box)
    u = vec / onp.maximum(onp.linalg.norm(vec, axis=2, keepdims=True), 1e-12); u[~valid] = 0.0
    def ps(ua, ub, va, vb):
        x = onp.einsum('nkd,nld->nkl', ua, ub)
        return onp.sum(0.5 * (5 * x ** 3 - 3 * x) * (va[:, :, None] & vb[:, None, :]), axis=(1, 2))
    s = ps(u, u, valid, valid); c = onp.full((len(pos), 4), onp.nan)
    for k in range(4):
        j = idx[:, k]; c[:, k] = onp.where(valid[:, k], ps(u, u[j], valid, valid[j]) / onp.sqrt(onp.maximum(s * s[j], 1e-12)), onp.nan)
    n_st = onp.sum(c <= -0.8, 1); n_ec = onp.sum((c >= -0.35) & (c <= 0.25), 1); four = valid.sum(1) == 4
    hexa = (n_st == 3) & (n_ec == 1) & four; cub = (n_st == 4) & four; cla = four & (n_ec >= 3)
    inter = ((n_st == 2) | (n_st == 3)) & ~hexa & ~cub & ~cla
    return float(onp.mean(hexa | cub | inter)), int(hexa.sum()), int(cub.sum())

for d in sys.argv[1:]:
    rows = [l.split() for l in open(f'{d}/npt_energy.xvg') if l.strip() and l[0] not in '#@']
    rho = onp.array([float(r[1]) for r in rows])
    blocks = [b.mean() for b in onp.array_split(rho, 10)]
    lines = open(f'{d}/npt.gro').read().splitlines()
    n = int(lines[1]); atoms = lines[2:2 + n]; box = onp.array([float(x) for x in lines[2 + n].split()[:3]])
    O = onp.array([[float(a[20:28]), float(a[28:36]), float(a[36:44])] for a in atoms if a[10:15].strip() == 'OW'])
    f, h, cu = chillplus(O, box)
    print(f"{d}: blocks {' '.join(f'{b:.1f}' for b in blocks)} | final frame ice-like {f:.3f} (hex {h}, cubic {cu}, n_O {len(O)})")
