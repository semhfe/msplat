# Cross-session check: Blender-side FK (kgs_io) + contract §9 projection formula
# vs the masks rendered by kgs-avatar (toy). Opaque GT Gaussian centres must land in the mask.
import sys, json, struct, zlib, numpy as np
sys.path.insert(0, "/Users/semhfe/Documents/kineticgs/blender/kgs_blender")
import kgs_io as k
T = "../../../out/toy_take"
a = k.Avatar(T + "/avatar_gt")
ps = k.PoseStream(T + "/pose")
v = json.load(open(T + "/views/views.json")); c = v["camera"]
def png_gray(p):
    d = open(p, "rb").read(); i = 8; idat = b""; w = h = 0
    while i < len(d):
        n = struct.unpack(">I", d[i:i+4])[0]; t = d[i+4:i+8]; body = d[i+8:i+8+n]
        if t == b"IHDR": w, h = struct.unpack(">II", body[:8]); bd, ct = body[8], body[9]
        if t == b"IDAT": idat += body
        i += 12 + n
    raw = zlib.decompress(idat); bpp = {0: 1, 2: 3, 6: 4, 4: 2}[ct]; stride = w * bpp
    out = np.zeros((h, stride), np.uint8); prev = np.zeros(stride, np.int32)
    for y in range(h):
        f = raw[y*(stride+1)]; line = np.frombuffer(raw[y*(stride+1)+1:(y+1)*(stride+1)], np.uint8).astype(np.int32)
        cur = np.zeros(stride, np.int32)
        for x in range(stride):
            left = cur[x-bpp] if x >= bpp else 0; up = prev[x]; ul = prev[x-bpp] if x >= bpp else 0
            if f == 0: p = 0
            elif f == 1: p = left
            elif f == 2: p = up
            elif f == 3: p = (left + up) // 2
            else:
                pa, pb, pc = abs(up-ul), abs(left-ul), abs(left+up-2*ul)
                p = left if pa <= pb and pa <= pc else (up if pb <= pc else ul)
            cur[x] = (line[x] + p) & 255
        out[y] = cur; prev = cur
    return out[:, ::bpp]
Grest = ps.skeleton.rest_world() if hasattr(ps, "skeleton") else None
print([n for n in dir(ps) if not n.startswith("_")][:20])
sk = ps.skeleton
B = np.linalg.inv(sk.rest_world())
tot_in = tot = 0
for t in [0, 3, 12, 25, 39]:
    G = sk.world(ps.rot[t], ps.root[t])
    M = G @ B
    A = np.einsum("nk,nkij->nij", a.skin_w, M[a.skin_idx])
    p = np.einsum("nij,nj->ni", A[:, :3, :3], a.mean) + A[:, :3, 3]
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    u = c["fx"] * x / (-z) + c["cx"]; vv = c["fy"] * y / z + c["cy"]
    col = np.floor(u).astype(int); row = np.floor(vv).astype(int)
    m = png_gray(T + "/views/" + v["frames"][t]["mask"])
    sel = a.opacity > 0.8
    ok = (col >= 0) & (col < 512) & (row >= 0) & (row < 424)
    inside = np.zeros(len(u), bool); inside[ok] = m[row[ok], col[ok]] > 127
    tot_in += (inside & sel).sum(); tot += sel.sum()
    print("frame", t, "opaque centres inside mask: %.4f" % ((inside & sel).sum() / sel.sum()))
print("total %.4f" % (tot_in / tot))
