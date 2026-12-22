#!/usr/bin/env python3
"""Export the Sonic Utopia Sandbox level and Sonic character from the Unity
decompilation assets into a single binary blob used by the PS3 port.

Run from the repository root:
    python3 PS3/tools/export_assets.py [--preview]
"""
import glob
import os
import re
import struct
import sys

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SCENE = os.path.join(ROOT, 'Assets/Sandbox/Sandbox.unity')
OUT_DIR = os.path.join(ROOT, 'PS3/data')
OUT_BIN = os.path.join(OUT_DIR, 'gamedata.bin')

# Meshes the first port leaves out: flowers and the invisible water colliders.
SKIP_MESHES = {'flowerpatch_small', 'water_col', 'water_col_001'}
SONIC_SMR = '172906'   # SkinnedMeshRenderer fileID of "Sonic" in the scene
SONIC_MESH = 'Assets/Mesh/Sonic_0.asset'
SONIC_MAT = 'Assets/Material/Sonic v2 tex.mat'

CELL = 16.0            # collision grid cell size, world units


# ----------------------------------------------------------------------------
# Unity YAML helpers
# ----------------------------------------------------------------------------
def build_guid_map():
    g2p = {}
    for m in glob.glob(os.path.join(ROOT, 'Assets/**/*.meta'), recursive=True):
        with open(m, encoding='utf-8', errors='replace') as f:
            t = f.read(400)
        g = re.search(r'guid: ([0-9a-f]{32})', t)
        if g:
            g2p[g.group(1)] = m[:-5]
    return g2p


def parse_docs(path):
    with open(path, encoding='utf-8', errors='replace') as f:
        txt = f.read()
    parts = re.split(r'(?m)^--- !u!(\d+) &(\d+)\n', txt)
    return {parts[i + 1]: (int(parts[i]), parts[i + 2])
            for i in range(1, len(parts), 3)}


def fvec(s, key):
    m = re.search(key + r': \{x:\s*([^,]+),\s*y:\s*([^,]+),\s*z:\s*([^,}\n]+)', s)
    return np.array([float(m.group(i)) for i in (1, 2, 3)])


def local_matrix(b):
    m = re.search(r'm_LocalRotation: \{x:\s*([^,]+),\s*y:\s*([^,]+),\s*z:\s*([^,]+),\s*w:\s*([^}]+)\}', b)
    x, y, z, w = [float(m.group(i)) for i in (1, 2, 3, 4)]
    n = (x * x + y * y + z * z + w * w) ** 0.5
    x, y, z, w = x / n, y / n, z / n, w / n
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    s = fvec(b, 'm_LocalScale')
    t = fvec(b, 'm_LocalPosition')
    M = np.eye(4)
    M[:3, :3] = R @ np.diag(s)
    M[:3, 3] = t
    return M


class Scene:
    def __init__(self, docs):
        self.docs = docs
        self.trs = {}
        self.tr_go = {}
        self.go_tr = {}
        for fid, (cls, b) in docs.items():
            if cls == 4:
                self.trs[fid] = b
                g = re.search(r'm_GameObject: \{fileID: (\d+)', b).group(1)
                self.tr_go[fid] = g
                self.go_tr[g] = fid
        self.cache = {}

    def world(self, tr):
        if tr in self.cache:
            return self.cache[tr]
        b = self.trs[tr]
        f = re.search(r'm_Father: \{fileID: (\d+)', b).group(1)
        M = local_matrix(b)
        if f != '0':
            M = self.world(f) @ M
        self.cache[tr] = M
        return M

    def name(self, go):
        m = re.search(r'm_Name: (.*)', self.docs[go][1])
        return m.group(1).strip() if m else ''


# ----------------------------------------------------------------------------
# Mesh / material / texture loading
# ----------------------------------------------------------------------------
def load_mesh(path):
    """Returns pos(n,3), nrm(n,3), uv(n,2), idx(k,) u16, subs [(start,count)], mesh name."""
    with open(path, encoding='utf-8', errors='replace') as f:
        t = f.read()
    name = re.search(r'm_Name: (.*)', t).group(1).strip()
    vd = t[t.find('m_VertexData:'):]
    vc = int(re.search(r'm_VertexCount: (\d+)', vd).group(1))
    ds = int(re.search(r'm_DataSize: (\d+)', vd).group(1))
    raw = bytes.fromhex(re.search(r'_typelessdata: ([0-9a-f]+)', vd).group(1))
    chs = [(int(s), int(o), int(d)) for s, o, f, d in re.findall(
        r'- stream: (\d+)\n      offset: (\d+)\n      format: (\d+)\n      dimension: (\d+)', vd[:3000])]
    # streams are stored one after the other; each stream has its own stride
    streams = sorted(set(c[0] for c in chs if c[2] > 0))
    strides = {}
    for s in streams:
        strides[s] = max(o + d * 4 for (ss, o, d) in chs if ss == s and d > 0)
    buf = np.frombuffer(raw, dtype=np.uint8)
    stream_arr = {}
    off = 0
    for s in streams:
        st = strides[s]
        stream_arr[s] = buf[off:off + vc * st].reshape(vc, st)
        off += vc * st
    assert off == len(raw), (off, len(raw))

    def chan(idx):
        s, o, d = chs[idx]
        return np.frombuffer(stream_arr[s][:, o:o + d * 4].tobytes(), dtype='<f4').reshape(vc, d).astype(np.float64)

    pos = chan(0)[:, :3]
    nrm = chan(1)[:, :3]
    uv = np.zeros((vc, 2))
    for ci in (3, 4, 5, 6):
        if chs[ci][2] == 2:
            uv = chan(ci)[:, :2]
            break
    idxhex = re.search(r'm_IndexBuffer: ([0-9a-f]*)', t).group(1)
    idx = np.frombuffer(bytes.fromhex(idxhex), dtype='<u2')
    subs = []
    for fb, ic in re.findall(r'firstByte: (\d+)\n    indexCount: (\d+)', t):
        subs.append((int(fb) // 2, int(ic)))
    skin = t.count('- weight[0]')
    bind = []
    if skin:
        bp = t[t.find('m_BindPose:'):]
        bp = bp[:bp.find('m_BoneNameHashes') if 'm_BoneNameHashes' in bp else len(bp)]
        for m in re.finditer(r'- e00: (\S+)\n\s+e01: (\S+)\n\s+e02: (\S+)\n\s+e03: (\S+)\n\s+'
                             r'e10: (\S+)\n\s+e11: (\S+)\n\s+e12: (\S+)\n\s+e13: (\S+)\n\s+'
                             r'e20: (\S+)\n\s+e21: (\S+)\n\s+e22: (\S+)\n\s+e23: (\S+)\n\s+'
                             r'e30: (\S+)\n\s+e31: (\S+)\n\s+e32: (\S+)\n\s+e33: (\S+)', bp):
            vals = [float(x) for x in m.groups()]
            bind.append(np.array(vals).reshape(4, 4))
        weights = []
        boneidx = []
        for m in re.finditer(r'- weight\[0\]: (\S+)\n\s+weight\[1\]: (\S+)\n\s+weight\[2\]: (\S+)\n\s+weight\[3\]: (\S+)\n\s+'
                             r'boneIndex\[0\]: (\S+)\n\s+boneIndex\[1\]: (\S+)\n\s+boneIndex\[2\]: (\S+)\n\s+boneIndex\[3\]: (\S+)', t):
            v = [float(x) for x in m.groups()]
            weights.append(v[:4])
            boneidx.append([int(x) for x in v[4:]])
    else:
        weights = boneidx = None
    return dict(name=name, pos=pos, nrm=nrm, uv=uv, idx=idx, subs=subs,
                weights=np.array(weights) if skin else None,
                boneidx=np.array(boneidx) if skin else None, bind=bind)


def load_material(path):
    with open(path, encoding='utf-8', errors='replace') as f:
        t = f.read()
    # _MainTex texture guid
    i = t.find('name: _MainTex')
    tex = None
    if i >= 0:
        m = re.search(r'm_Texture: \{fileID: 2800000, guid: ([0-9a-f]+)', t[i:i + 400])
        if m:
            tex = m.group(1)
    # _Color
    col = [1.0, 1.0, 1.0, 1.0]
    i = t.find('name: _Color\n')
    if i >= 0:
        m = re.search(r'second: \{r: ([^,]+), g: ([^,]+), b: ([^,]+), a: ([^}]+)\}', t[i:i + 200])
        if m:
            col = [float(m.group(k)) for k in (1, 2, 3, 4)]
    return dict(tex=tex, color=col)


def pot(x):
    p = 1
    while p < x:
        p *= 2
    return p


def convert_texture(path, max_size=512):
    im = Image.open(path).convert('RGBA')
    w, h = im.size
    nw, nh = min(pot(w), max_size), min(pot(h), max_size)
    if (nw, nh) != (w, h):
        im = im.resize((nw, nh))
    arr = np.asarray(im, dtype=np.uint8)
    cut = (arr[:, :, 3] < 128).mean() > 0.02
    # A8R8G8B8 texture: bytes in memory A,R,G,B
    out = np.empty((nh, nw, 4), dtype=np.uint8)
    out[:, :, 0] = arr[:, :, 3]
    out[:, :, 1] = arr[:, :, 0]
    out[:, :, 2] = arr[:, :, 1]
    out[:, :, 3] = arr[:, :, 2]
    return nw, nh, out.tobytes(), cut


# ----------------------------------------------------------------------------
# Main export
# ----------------------------------------------------------------------------
def main():
    preview = '--preview' in sys.argv
    g2p = build_guid_map()
    docs = parse_docs(SCENE)
    sc = Scene(docs)

    renderers = {}   # go -> (materials guids, mesh guid)
    for fid, (cls, b) in docs.items():
        if cls == 33:
            go = re.search(r'm_GameObject: \{fileID: (\d+)', b).group(1)
            m = re.search(r'm_Mesh: \{fileID: \d+(?:, guid: ([0-9a-f]+))?', b)
            renderers.setdefault(go, {})['mesh'] = m.group(1) if m else None
        elif cls == 23:
            go = re.search(r'm_GameObject: \{fileID: (\d+)', b).group(1)
            mats = re.findall(r'- \{fileID: 2100000(?:, guid: ([0-9a-f]+))?', b)
            renderers.setdefault(go, {})['mats'] = mats

    textures = []        # list of (path, name, w, h, bytes)
    tex_index = {}
    materials = []       # list of (r,g,b, texidx, cut)
    mat_index = {}

    def get_tex(guid):
        if guid is None:
            return 0
        path = g2p.get(guid)
        if not path or not os.path.exists(path):
            print('  missing texture', guid)
            return -1
        if path in tex_index:
            return tex_index[path]
        w, h, data, cut = convert_texture(path)
        tex_index[path] = len(textures)
        textures.append(dict(path=path, name=os.path.basename(path), w=w, h=h, data=data, cut=cut))
        return tex_index[path]

    # texture 0 is a plain white 4x4 texture used by untextured materials
    tex_index['<white>'] = len(textures)
    textures.append(dict(path='<white>', name='white', w=4, h=4,
                         data=b'\xff' * (4 * 4 * 4), cut=False))

    def get_mat(path):
        if path in mat_index:
            return mat_index[path]
        md = load_material(path)
        ti = get_tex(md['tex'])
        cut = 1 if (ti > 0 and textures[ti]['cut']) else 0
        mat_index[path] = len(materials)
        materials.append(dict(r=md['color'][0], g=md['color'][1], b=md['color'][2], tex=ti, cut=cut,
                              name=os.path.basename(path)))
        return mat_index[path]

    meshes = []          # dict(vbo bytes, ibo u16 array, subs[(matidx,start,count)], dynamic)
    coll_tris = []       # world space triangles of terrainTop for collision

    # --- level meshes (world space) ---
    for go, r in renderers.items():
        if 'mesh' not in r or 'mats' not in r:
            continue
        mguid = r['mesh']
        mpath = g2p.get(mguid) if mguid else None
        if not mpath or not os.path.exists(mpath):
            continue
        name = sc.name(go)
        if name in SKIP_MESHES:
            print('skip', name)
            continue
        mesh = load_mesh(mpath)
        M = sc.world(sc.go_tr[go])
        pos = mesh['pos']
        nrm = mesh['nrm']
        wp = (pos @ M[:3, :3].T) + M[:3, 3]
        N3 = np.linalg.inv(M[:3, :3]).T
        wn = nrm @ N3.T
        ln = np.linalg.norm(wn, axis=1, keepdims=True)
        ln[ln < 1e-12] = 1.0
        wn = wn / ln
        vdata = np.concatenate([wp, wn, mesh['uv']], axis=1).astype('>f4')
        subs = []
        idx_all = []
        cur = 0
        for si, (start, count) in enumerate(mesh['subs']):
            if count == 0:
                continue
            matguid = r['mats'][min(si, len(r['mats']) - 1)] if r['mats'] else None
            matpath = g2p.get(matguid) if matguid else None
            mi = get_mat(matpath) if matpath else -1
            subs.append((mi, cur, count))
            idx_all.append(mesh['idx'][start:start + count])
            cur += count
        ibo = np.concatenate(idx_all) if idx_all else np.zeros(0, dtype='>u2')
        meshes.append(dict(name=name, pos=wp, vbo=vdata.tobytes(), ibo=ibo, subs=subs, dynamic=0,
                           nverts=len(wp)))
        print(f'level mesh {name:24s} verts {len(wp):6d} tris {len(ibo)//3:6d} subs {len(subs)}')
        # collision: terrain top only
        if name.startswith('terrainTop'):
            tri = ibo[:len(ibo) // 3 * 3].reshape(-1, 3).astype(np.int32)
            coll_tris.append(wp[tri])

    # --- Sonic character (skinned mesh posed by the scene rig) ---
    sonic_mesh = load_mesh(os.path.join(ROOT, SONIC_MESH))
    smr = docs[SONIC_SMR][1]
    bone_ids = re.findall(r'm_Bones:\n((?:  - \{fileID: \d+\}\n)+)', smr)[0]
    bone_tr = re.findall(r'\{fileID: (\d+)\}', bone_ids)
    print('sonic bones', len(bone_tr), 'bindposes', len(sonic_mesh['bind']))
    pos = sonic_mesh['pos']
    nrm = sonic_mesh['nrm']
    out_pos = np.zeros_like(pos)
    out_nrm = np.zeros_like(nrm)
    W = sonic_mesh['weights']
    BI = sonic_mesh['boneidx']
    skin_mats = []
    skin_nrm = []
    for i, tr in enumerate(bone_tr):
        B = sonic_mesh['bind'][i] if i < len(sonic_mesh['bind']) else np.eye(4)
        bw = sc.world(tr)
        S = bw @ B
        skin_mats.append(S)
        skin_nrm.append(np.linalg.inv(S[:3, :3]).T)
    for b in range(4):
        w = W[:, b]
        bi = BI[:, b]
        for i in range(len(bone_tr)):
            m = (bi == i) & (w > 0)
            if not m.any():
                continue
            S = skin_mats[i]
            out_pos[m] += w[m, None] * ((pos[m] @ S[:3, :3].T) + S[:3, 3])
            out_nrm[m] += w[m, None] * (nrm[m] @ skin_nrm[i].T)
    ln = np.linalg.norm(out_nrm, axis=1, keepdims=True)
    ln[ln < 1e-12] = 1.0
    out_nrm = out_nrm / ln
    print('sonic world bbox', out_pos.min(0), out_pos.max(0))
    # recentre on origin (feet at y=0) so the runtime can place it at the feet position
    bbmin = out_pos.min(0)
    bbmax = out_pos.max(0)
    center = np.array([(bbmin[0] + bbmax[0]) * 0.5, bbmin[1], (bbmin[2] + bbmax[2]) * 0.5])
    sonic_pos = out_pos - center
    vdata = np.concatenate([sonic_pos, out_nrm, sonic_mesh['uv']], axis=1).astype('>f4')
    mi = get_mat(os.path.join(ROOT, SONIC_MAT))
    sonic_idx = []
    sonic_subs = []
    cur = 0
    for start, count in sonic_mesh['subs']:
        sonic_idx.append(sonic_mesh['idx'][start:start + count])
        sonic_subs.append((mi, cur, count))
        cur += count
    sonic_ibo = np.concatenate(sonic_idx).astype('>u2')
    sonic_idx_num = len(meshes)
    meshes.append(dict(name='Sonic', pos=sonic_pos, vbo=vdata.tobytes(), ibo=sonic_ibo, subs=sonic_subs,
                       dynamic=1, nverts=len(sonic_pos)))
    print('sonic height', bbmax[1] - bbmin[1], 'width', bbmax[0] - bbmin[0], 'depth', bbmax[2] - bbmin[2])

    # --- collision grid from terrainTop ---
    ctri = np.concatenate(coll_tris) if coll_tris else np.zeros((0, 3, 3))
    ctri = ctri[np.abs(ctri[:, :, 1]).max(axis=1) < 1e6]
    print('collision tris', len(ctri))
    cmin = ctri.reshape(-1, 3).min(0)
    cmax = ctri.reshape(-1, 3).max(0)
    minX, minZ = cmin[0] - CELL, cmin[2] - CELL
    gw = int(np.ceil((cmax[0] + CELL - minX) / CELL))
    gh = int(np.ceil((cmax[2] + CELL - minZ) / CELL))
    print('collision grid', gw, gh, 'bounds', cmin, cmax)
    cells = {}
    tmin = ctri.min(axis=1)
    tmax = ctri.max(axis=1)
    for ti in range(len(ctri)):
        # skip triangles that are nearly vertical walls for ground queries? keep all
        x0 = int((tmin[ti, 0] - minX) // CELL)
        x1 = int((tmax[ti, 0] - minX) // CELL)
        z0 = int((tmin[ti, 2] - minZ) // CELL)
        z1 = int((tmax[ti, 2] - minZ) // CELL)
        if (x1 - x0) > 200 or (z1 - z0) > 200:
            continue
        for cz in range(z0, z1 + 1):
            for cx in range(x0, x1 + 1):
                cells.setdefault(cz * gw + cx, []).append(ti)
    cell_start = np.zeros(gw * gh + 1, dtype='>u4')
    cell_idx = []
    for c in range(gw * gh):
        cell_start[c] = len(cell_idx)
        cell_idx.extend(cells.get(c, []))
    cell_start[gw * gh] = len(cell_idx)
    cell_idx = np.array(cell_idx, dtype='>u4')
    print('collision cell refs', len(cell_idx))

    # spawn: open grassy spot in the level; ground height comes from the collision grid
    spawn_x, spawn_y, spawn_z = 150.0, 8.0, -900.0
    sa = ctri.dot(np.array([0.0, 0.0, 0.0]))  # no-op to keep numpy imported state
    def ground_at(x, z):
        cx = int((x - minX) // CELL)
        cz = int((z - minZ) // CELL)
        cand = cells.get(cz * gw + cx, [])
        best = None
        for ti in cand:
            a, b2, c2 = ctri[ti]
            d = (b2[2] - c2[2]) * (a[0] - c2[0]) + (c2[0] - b2[0]) * (a[2] - c2[2])
            if abs(d) < 1e-9:
                continue
            l0 = ((b2[2] - c2[2]) * (x - c2[0]) + (c2[0] - b2[0]) * (z - c2[2])) / d
            l1 = ((c2[2] - a[2]) * (x - c2[0]) + (a[0] - c2[0]) * (z - c2[2])) / d
            l2 = 1 - l0 - l1
            if l0 < -1e-4 or l1 < -1e-4 or l2 < -1e-4:
                continue
            y = a[1] * l0 + b2[1] * l1 + c2[1] * l2
            if best is None or y > best:
                best = y
        return best
    gy = ground_at(spawn_x, spawn_z)
    if gy is not None:
        spawn_y = float(gy)
    print('spawn', spawn_x, spawn_y, spawn_z)

    # ------------------------------------------------------------------
    # Build blob
    # ------------------------------------------------------------------
    blob = bytearray()

    def align(a=16):
        while len(blob) % a:
            blob.append(0)

    def put(b, off=False):
        p = len(blob)
        blob.extend(b)
        return p

    header_off = put(b'\0' * 64)
    tex_entries = []
    for tx in textures:
        align(128)
        off = put(tx['data'])
        tex_entries.append((tx['w'], tx['h'], off, 1 if tx['cut'] else 0))
    mat_entries = [(m['r'], m['g'], m['b'], m['tex'], m['cut']) for m in materials]
    mesh_entries = []
    sub_entries = []
    for mi, mesh in enumerate(meshes):
        align(128)
        vbo_off = put(mesh['vbo'])
        vbo_bytes = len(mesh['vbo'])
        align(128)
        ibo_off = put(mesh['ibo'].astype('>u2').tobytes())
        ibo_bytes = len(mesh['ibo']) * 2
        first_sub = len(sub_entries)
        for (matidx, start, count) in mesh['subs']:
            sub_entries.append((mi, matidx, start, count))
        mesh_entries.append((vbo_off, vbo_bytes, mesh['nverts'], ibo_off, ibo_bytes,
                             mesh['dynamic'], first_sub, len(mesh['subs'])))
    coll_header_off = put(b'\0' * 48)
    align(16)
    coll_tri_off = put(ctri.astype('>f4').tobytes())
    cell_start_off = put(cell_start.tobytes())
    cell_idx_off = put(cell_idx.tobytes())

    align(16)
    tex_tab_off = put(b''.join(struct.pack('>IIII', *e) for e in tex_entries))
    mat_tab_off = put(b''.join(struct.pack('>fffii', e[0], e[1], e[2], e[3], e[4]) for e in mat_entries))
    mesh_tab_off = put(b''.join(struct.pack('>IIIIIIII', *e) for e in mesh_entries))
    sub_tab_off = put(b''.join(struct.pack('>IIII', *e) for e in sub_entries))

    # collision header: magic, triCount, triOff, cellStartOff, cellIdxOff, cellIdxCount, minX,minZ,cell, gw, gh
    struct.pack_into('>IIIIIIfffII', blob, coll_header_off, 0x43545553, len(ctri), coll_tri_off,
                     cell_start_off, cell_idx_off, len(cell_idx), minX, minZ, CELL, gw, gh)

    struct.pack_into('>IIIIIIIIIIIfff', blob, 0,
                     0x50545553, 1, len(textures), len(materials), len(meshes), len(sub_entries),
                     tex_tab_off, mat_tab_off, mesh_tab_off, sub_tab_off, coll_header_off,
                     spawn_x, spawn_y, spawn_z)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_BIN, 'wb') as f:
        f.write(blob)
    print(f'wrote {OUT_BIN}: {len(blob)/1e6:.2f} MB; textures {len(textures)} materials {len(materials)} '
          f'meshes {len(meshes)} submeshes {len(sub_entries)}')
    for tx in textures:
        print('  tex', tx['name'], tx['w'], tx['h'], 'cut' if tx['cut'] else '')
    for m in materials:
        print('  mat', m['name'], '(%.2f %.2f %.2f) tex %d cut %d' % (m['r'], m['g'], m['b'], m['tex'], m['cut']))




def make_preview(meshes, textures, materials, sx, sy, sz):
    sys.path.insert(0, os.path.dirname(__file__))
    from swrast import render_mesh, look_at, perspective, save
    tex_datas = []
    for tx in textures:
        a = np.frombuffer(tx['data'], dtype=np.uint8).reshape(tx['h'], tx['w'], 4)
        rgb = a[:, :, [1, 2, 3]].astype(np.float32) / 255.0
        tex_datas.append(rgb)
    white = np.ones((4, 4, 3), dtype=np.float32)

    def draw(mesh_indices, eye, target, w, h, path, fov=60, near=0.5, far=6000):
        tp = []
        tu = []
        tc = []
        tt = []
        for mi in mesh_indices:
            mesh = meshes[mi]
            v = np.frombuffer(mesh['vbo'], dtype='>f4').reshape(-1, 8).astype(np.float64)
            pos = v[:, 0:3]
            uv = v[:, 6:8]
            ib = mesh['ibo'].astype(np.int32)
            # drop triangles with ridiculously long edges (mesh glitches)
            for (matidx, start, count) in mesh['subs']:
                if count <= 0:
                    continue
                tri = ib[start:start + count // 3 * 3].reshape(-1, 3)
                tp.append(pos[tri])
                tu.append(uv[tri])
                m = materials[matidx] if matidx >= 0 else dict(r=1, g=1, b=1, tex=-1)
                tc.append(np.tile(np.array([m['r'], m['g'], m['b']]) * materials[matidx]['tex'] if False else
                                  np.array([m['r'], m['g'], m['b']]), (len(tri), 1)))
                tt.append(tex_datas[m['tex']] if m['tex'] >= 0 else None)
        tp = np.concatenate(tp)
        tu = np.concatenate(tu)
        tc = np.concatenate(tc)
        mv = look_at(eye, target)
        p = perspective(fov, w / float(h), near, far)
        # group by texture
        groups = {}
        gi = 0
        for mi in mesh_indices:
            for (matidx, start, count) in meshes[mi]['subs']:
                texid = materials[matidx]['tex'] if matidx >= 0 else -1
                groups.setdefault(texid, []).append(gi)
                gi += 1
        # need index slices: rebuild mapping of appended arrays
        slices = []
        cur = 0
        for mi in mesh_indices:
            mesh = meshes[mi]
            for (matidx, start, count) in mesh['subs']:
                if count <= 0:
                    continue
                n = count // 3
                slices.append((cur, cur + n, materials[matidx]['tex'] if matidx >= 0 else -1))
                cur += n
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[:] = np.array([110, 160, 225], dtype=np.float32) / 255.0
        zbuf = np.full((h, w), 1e30, dtype=np.float32)
        for (a, b, texid) in slices:
            tex = tex_datas[texid] if texid >= 0 else None
            if tex is None:
                tex = white
            sub = render_mesh(tp[a:b], tu[a:b], tc[a:b], tex, mv, p, w, h, bg=(110, 160, 225))
            # combine using own z-buffer: cheap: take non-bg pixels
            bgc = np.array([110, 160, 225], dtype=np.float32) / 255.0
            mask = np.any(np.abs(sub - bgc) > 1e-4, axis=2)
            img[mask] = sub[mask]
        save(img, path)

    for tx in textures:
        a = np.frombuffer(tx['data'], dtype=np.uint8).reshape(tx['h'], tx['w'], 4)
        Image.fromarray(a[:, :, [1, 2, 3]]).save(os.path.join(ROOT, 'PS3/preview/tex_%s.png' % tx['name'].replace(' ', '_')))

    # top-down map of the level
    all_tp = []
    for mesh in meshes:
        if mesh['dynamic']:
            continue
        v = np.frombuffer(mesh['vbo'], dtype='>f4').reshape(-1, 8)
        ib = mesh['ibo'].astype(np.int32)[:len(mesh['ibo']) // 3 * 3].reshape(-1, 3)
        all_tp.append(v[ib, 0:3])
    all_tp = np.concatenate(all_tp)
    mn = all_tp.reshape(-1, 3).min(0)
    mx = all_tp.reshape(-1, 3).max(0)
    W = 800
    H = int(W * (mx[2] - mn[2]) / (mx[0] - mn[0]))
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[:] = 0.1
    scr = np.empty((len(all_tp) * 3, 2), dtype=np.int32)
    scr[:, 0] = ((all_tp[:, :, 0] - mn[0]) / (mx[0] - mn[0]) * (W - 1)).reshape(-1).astype(np.int32)
    scr[:, 1] = ((all_tp[:, :, 2] - mn[2]) / (mx[2] - mn[2]) * (H - 1)).reshape(-1).astype(np.int32)
    scr = scr.reshape(-1, 3, 2)
    hgt = all_tp[:, :, 1].reshape(-1)
    # draw wireframe-ish points sampled
    step = max(1, len(all_tp) // 60000)
    for t in range(0, len(all_tp), step):
        for k in range(3):
            x, y = scr[t, k]
            if 0 <= x < W and 0 <= y < H:
                hh = np.clip((hgt[t * 3 + k] - mn[1]) / (mx[1] - mn[1]), 0, 1)
                img[H - 1 - y, x] = [0.2 + 0.8 * hh, 0.9 - 0.6 * hh, 0.3]
    sxr = int((sx - mn[0]) / (mx[0] - mn[0]) * (W - 1))
    szr = int((sz - mn[2]) / (mx[2] - mn[2]) * (H - 1))
    img[H - 1 - szr, max(0, min(W - 1, sxr))] = [1, 0, 0]
    save(img, os.path.join(ROOT, 'PS3/preview/level_map.png'))
    print('preview written')


if __name__ == '__main__':
    main()
