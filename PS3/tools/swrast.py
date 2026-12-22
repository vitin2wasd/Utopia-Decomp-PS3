"""Tiny numpy software rasterizer used only to preview exported geometry."""
import numpy as np
from PIL import Image


def render_mesh(tri_pos, tri_uv, tri_col, tex, mv, proj, w, h, bg=(20, 30, 60), img=None, zbuf=None,
                alpha_cut=False):
    """tri_pos: (n,3,3) world positions, tri_uv: (n,3,2), tri_col: (n,3,3) or None,
    tex: RGBA (th,tw,4) float array or None. mv: 4x4 model-view (column vector), proj: 4x4."""
    if img is None:
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[:] = np.array(bg, dtype=np.float32) / 255.0
    if zbuf is None:
        zbuf = np.full((h, w), 1e30, dtype=np.float32)
    if len(tri_pos) == 0:
        return img
    P = np.concatenate([tri_pos.reshape(-1, 3), np.ones((len(tri_pos) * 3, 1))], 1)
    C = (P @ mv.T) @ proj.T
    cw = C[:, 3]
    if not (cw > 1e-6).all():
        keep = (cw > 1e-6).reshape(-1, 3).all(1)
        tri_pos = tri_pos[keep]
        tri_uv = tri_uv[keep]
        if tri_col is not None:
            tri_col = tri_col[keep]
        C = C.reshape(-1, 3, 4)[keep].reshape(-1, 4)
        cw = C[:, 3]
        if len(tri_pos) == 0:
            return img
    ndc = C[:, :3] / cw[:, None]
    sx = ((ndc[:, 0] * 0.5 + 0.5) * w).reshape(-1, 3)
    sy = ((1.0 - (ndc[:, 1] * 0.5 + 0.5)) * h).reshape(-1, 3)
    sz = ndc[:, 2].reshape(-1, 3)
    uv = tri_uv.reshape(-1, 3, 2)
    th, tw = tex.shape[:2] if tex is not None else (1, 1)
    for i in range(len(sx)):
        x = sx[i]
        y = sy[i]
        x0 = max(0, int(np.floor(x.min())))
        x1 = min(w - 1, int(np.ceil(x.max())))
        y0 = max(0, int(np.floor(y.min())))
        y1 = min(h - 1, int(np.ceil(y.max())))
        if x1 < 0 or y1 < 0 or x0 >= w or y0 >= h:
            continue
        if x1 < x0 or y1 < y0:
            continue
        if (x1 - x0) > 0.9 * w and (y1 - y0) > 0.9 * h:
            continue  # huge clipped triangle: skip in preview
        den = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if abs(den) < 1e-9:
            continue
        gx = np.arange(x0, x1 + 1, dtype=np.float32)[None, :] + 0.5
        gy = np.arange(y0, y1 + 1, dtype=np.float32)[:, None] + 0.5
        l0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / den
        l1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / den
        l2 = 1.0 - l0 - l1
        mask = (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
        if not mask.any():
            continue
        z = sz[i, 0] * l0 + sz[i, 1] * l1 + sz[i, 2] * l2
        sub = zbuf[y0:y1 + 1, x0:x1 + 1]
        upd = mask & (z < sub)
        if not upd.any():
            continue
        if tex is not None:
            u = uv[i, 0, 0] * l0 + uv[i, 1, 0] * l1 + uv[i, 2, 0] * l2
            v = uv[i, 0, 1] * l0 + uv[i, 1, 1] * l1 + uv[i, 2, 1] * l2
            tu = np.mod((u * tw).astype(np.int32), tw)
            tv = np.mod(((1.0 - v) * th).astype(np.int32), th)
            t = tex[tv, tu]
            col = t[:, :, :3]
            if alpha_cut:
                upd = upd & (t[:, :, 3] >= 0.5)
                if not upd.any():
                    continue
                    # (fallthrough is not possible here; upd re-check above)
            if tri_col is not None:
                col = col * tri_col[i].reshape(1, 1, 3)
        else:
            base = tri_col[i].reshape(1, 1, 3) if tri_col is not None else np.full((1, 1, 3), 0.7)
            col = np.broadcast_to(base, z.shape + (3,))
        sub[upd] = z[upd]
        img[y0:y1 + 1, x0:x1 + 1][upd] = col[upd]
    return img


def look_at(eye, target, up=(0, 1, 0)):
    eye = np.array(eye, dtype=np.float64)
    target = np.array(target, dtype=np.float64)
    up = np.array(up, dtype=np.float64)
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -np.dot(s, eye)
    m[1, 3] = -np.dot(u, eye)
    m[2, 3] = np.dot(f, eye)
    return m


def perspective(fovy_deg, aspect, near, far):
    f = 1.0 / np.tan(np.radians(fovy_deg) / 2.0)
    m = np.zeros((4, 4))
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def save(img, path, scale=1):
    im = Image.fromarray(np.clip(img * 255.0, 0, 255).astype(np.uint8))
    if scale != 1:
        im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    im.save(path)
