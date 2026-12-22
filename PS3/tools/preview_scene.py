#!/usr/bin/env python3
"""Offline software-render preview of the exported PS3 game data (no PS3 needed)."""
import os
import struct
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from swrast import render_mesh, look_at, perspective, save  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
BIN = os.path.join(ROOT, 'PS3/data/gamedata.bin')
OUT = os.path.join(ROOT, 'PS3/preview')


def main():
    b = open(BIN, 'rb').read()
    (magic, ver, nt, nm, nmesh, nsub, tto, mto, meo, suo, coff, sx, sy, sz) = struct.unpack_from('>IIIIIIIIIIIfff', b, 0)
    texs = [struct.unpack_from('>IIII', b, tto + i * 16) for i in range(nt)]
    mats = [struct.unpack_from('>fffii', b, mto + i * 20) for i in range(nm)]
    meshes = [struct.unpack_from('>IIIIIIII', b, meo + i * 32) for i in range(nmesh)]
    subs = [struct.unpack_from('>IIII', b, suo + i * 16) for i in range(nsub)]
    tdata = []
    for (w, h, off, fl) in texs:
        a = np.frombuffer(b[off:off + w * h * 4], dtype=np.uint8).reshape(h, w, 4)
        rgba = np.empty((h, w, 4), dtype=np.float32)
        # blob stores A8R8G8B8 texture bytes in memory order A,R,G,B
        rgba[:, :, 0] = a[:, :, 1] / 255.0
        rgba[:, :, 1] = a[:, :, 2] / 255.0
        rgba[:, :, 2] = a[:, :, 3] / 255.0
        rgba[:, :, 3] = a[:, :, 0] / 255.0
        tdata.append(rgba)

    MESHNAMES = ['terrainTop0','waterfall','grass2','terrainSides1','water','lakebed','blocks','terrainSides0','grass1','labyrinth','cliffs','terrainTop1','grass0','grass3','gemcave','default','loopdrop1','loopdrop','loop3','loop2','loop1','loop0','sonic']

    def load_mesh_full(i):
        vbo, vbytes, nv, ibo, ibytes, dyn, fs, ns = meshes[i]
        v = np.frombuffer(b[vbo:vbo + vbytes], dtype='>f4').reshape(nv, 8).astype(np.float64)
        idx = np.frombuffer(b[ibo:ibo + ibytes], dtype='>u2')
        return v[:, 0:3], v[:, 3:6], v[:, 6:8], idx

    def render(eye, target, w, h, path, sonic_pos=None, sonic_yaw=0.0, fov=60):
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[:] = np.array([110, 160, 225], dtype=np.float32) / 255.0
        zbuf = np.full((h, w), 1e30, dtype=np.float32)
        mv = look_at(eye, target)
        p = perspective(fov, w / float(h), 0.3, 6000.0)
        light = np.array([0.35, 0.8, 0.45])
        light /= np.linalg.norm(light)
        skipn = set(os.environ.get('SKIP','').split(','))
        for mi, (vbo, vbytes, nv, ibo, ibytes, dyn, fs, ns) in enumerate(meshes):
            if MESHNAMES[mi] in skipn:
                continue
            pos, nrm, uv, idx = load_mesh_full(mi)
            if dyn:
                if sonic_pos is None:
                    continue
                c, sn = np.cos(sonic_yaw), np.sin(sonic_yaw)
                pos = pos @ np.array([[c, 0, -sn], [0, 1, 0], [sn, 0, c]]) + np.array(sonic_pos)
            for k in range(fs, fs + ns):
                (smi, matidx, st, cnt) = subs[k]
                tri = idx[st:st + cnt // 3 * 3].reshape(-1, 3).astype(np.int32)
                tp = pos[tri]
                # cheap frustum cull by triangle centroid distance
                cen = tp.mean(1)
                d = np.linalg.norm(cen - np.array(eye), axis=1)
                far = cen[:, 2] - eye[2]
                m = (d < 5500) & (np.abs(tp).max(axis=(1, 2)) < 1e6)
                # cull huge degenerate tris
                edge = np.abs(tp[:, 0] - tp[:, 2]).max(1)
                m &= edge < 2000
                if not m.any():
                    continue
                tp = tp[m]
                tuv = uv[tri[m]]
                r, g, bl, ti, cut = mats[matidx]
                col = np.stack([np.full(len(tp), r), np.full(len(tp), g), np.full(len(tp), bl)], 1)
                tex = tdata[ti] if ti >= 0 else np.ones((2, 2, 4), dtype=np.float32)
                if ti < 0:
                    tex[:, :, 0] = r
                    tex[:, :, 1] = g
                    tex[:, :, 2] = bl
                    tex[:, :, 3] = 1.0
                    col = None
                # lighting on vertices
                n3 = nrm[tri[m]]
                dif = np.clip(n3 @ light, 0.0, 1.0) * 0.65 + 0.45
                if col is not None:
                    col = col * dif.mean(1, keepdims=True)
                if col is not None:
                    # simple shading per triangle: scale texture via col in a wrapper
                    pass
                render_mesh(tp, tuv, col, tex, mv, p, w, h,
                            img=img, zbuf=zbuf, alpha_cut=bool(cut))
        save(img, path)

    # ground height at spawn from collision data
    magicc, ctri, trioff, cstart, cidx, cidxcount, minx, minz, cell, gw, gh = struct.unpack_from('>IIIIIIfffII', b, coff)
    tris = np.frombuffer(b[trioff:trioff + ctri * 36], dtype='>f4').reshape(-1, 3, 3)

    def ground(x, z):
        cx = int((x - minx) // cell)
        cz = int((z - minz) // cell)
        c = cz * gw + cx
        s0, s1 = struct.unpack_from('>II', b, cstart + c * 4)
        best = None
        for ti in np.frombuffer(b[cidx + s0 * 4:cidx + s1 * 4], dtype='>u4'):
            a, bb, cc = tris[ti]
            d = (bb[2] - cc[2]) * (a[0] - cc[0]) + (cc[0] - bb[0]) * (a[2] - cc[2])
            if abs(d) < 1e-9:
                continue
            l0 = ((bb[2] - cc[2]) * (x - cc[0]) + (cc[0] - bb[0]) * (z - cc[2])) / d
            l1 = ((cc[2] - a[2]) * (x - cc[0]) + (a[0] - cc[0]) * (z - cc[2])) / d
            l2 = 1 - l0 - l1
            if l0 < -1e-4 or l1 < -1e-4 or l2 < -1e-4:
                continue
            y = a[1] * l0 + bb[1] * l1 + cc[1] * l2
            if best is None or y > best:
                best = y
        return best

    args = [float(a) for a in sys.argv[1:4]]
    if len(args) >= 2:
        sx, sz = args[0], args[1]
    yaw = args[2] if len(args) >= 3 else 0.0
    gy = ground(sx, sz)
    print('ground at spawn', sx, sz, '=', gy)
    if gy is None:
        gy = 60.0
    sp = (sx, gy, sz)
    import math
    fx, fz = math.sin(yaw), math.cos(yaw)
    tag = sys.argv[4] if len(sys.argv) >= 5 else 'tp'
    eye = (sx - fx * 6.0, gy + 2.6, sz - fz * 6.0)
    tgt = (sx + fx * 6.0, gy + 1.0, sz + fz * 6.0)
    render(eye, tgt, 640, 360, os.path.join(OUT, 'scene_%s.png' % tag), sonic_pos=sp, fov=65)
    render((sx + 0.0, gy + 0.5, sz - 1.8), (sx, gy + 0.35, sz), 400, 400,
           os.path.join(OUT, 'sonic_close.png'), sonic_pos=sp, sonic_yaw=yaw, fov=45)
    print('done')


if __name__ == '__main__':
    main()
