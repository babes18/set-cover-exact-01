import os

def solve_one(U, masks):
    full = (1 << U) - 1
    masks = list(set(m for m in masks if m))
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    masks.sort(key=lambda m: -m.bit_count())
    keep = []
    for m in masks:
        for k in keep:
            if m & ~k == 0:
                break
        else:
            keep.append(m)
    masks = keep
    M = len(masks)
    cover = [[] for _ in range(U)]
    elems = []
    for i, m in enumerate(masks):
        es = []
        mm = m
        while mm:
            b = mm & -mm
            e = b.bit_length() - 1
            cover[e].append(i)
            es.append(e)
            mm ^= b
        elems.append(es)
    coverbits = []
    conflict = []
    for e in range(U):
        bits = 0
        c = 0
        for i in cover[e]:
            bits |= 1 << i
            c |= masks[i]
        coverbits.append(bits)
        conflict.append(c)
    maxsz = masks[0].bit_count()
    deg = [len(c) for c in cover]

    # dual weights: w[e]>=0, sum over any set <=1; sum over uncovered = LB.
    # Start from 1/degree, scale to feasibility, then coordinate-ascent.
    order = sorted(range(U), key=lambda e: deg[e])
    w = [1.0 / deg[e] for e in range(U)]
    mx = 0.0
    for es in elems:
        s = 0.0
        for e in es:
            s += w[e]
        if s > mx:
            mx = s
    w = [x / mx for x in w]
    for _ in range(4):
        slack = []
        for es in elems:
            s = 1.0
            for e in es:
                s -= w[e]
            slack.append(s)
        moved = False
        for e in order:
            d = 1.0
            for i in cover[e]:
                if slack[i] < d:
                    d = slack[i]
            if d > 1e-12:
                w[e] += d
                moved = True
                for i in cover[e]:
                    slack[i] -= d
        if not moved:
            break
    wtot = sum(w)

    def packing_lb(unc):
        cnt = 0
        u = unc
        while u:
            b = u & -u
            cnt += 1
            u &= ~conflict[b.bit_length() - 1]
        return cnt

    # greedy upper bounds, plain and weight-guided
    ub = U + 1
    for mode in range(3):
        unc = full
        cnt = 0
        while unc:
            bi = -1
            bg = -1.0
            for i, m in enumerate(masks):
                gain = m & unc
                g = gain.bit_count()
                if mode == 1:
                    g = g * 64 - m.bit_count()
                elif mode == 2:
                    s = 0.0
                    for e in elems[i]:
                        if unc >> e & 1:
                            s += w[e]
                    g = s + g * 0.001
                if g > bg:
                    bg = g
                    bi = i
            unc &= ~masks[bi]
            cnt += 1
        if cnt < ub:
            ub = cnt

    lb = int(wtot - 1e-9)
    if wtot - lb > 1e-9:
        lb += 1
    sizes = sorted((m.bit_count() for m in masks), reverse=True)
    acc = 0
    size_lb = 0
    while acc < U:
        acc += sizes[size_lb]
        size_lb += 1
    lb = max(lb, packing_lb(full), size_lb)
    if lb >= ub:
        return ub

    allsets = (1 << M) - 1
    fail = {}

    def dfs(unc, rem, banned, wsum, lw, depth, slack):
        # propagation loop: forced sets for degree-1 elements
        while True:
            if not unc:
                return True
            if rem == 0:
                return False
            if wsum > rem + 1e-9:
                return False
            if unc.bit_count() > rem * maxsz:
                return False
            if packing_lb(unc) > rem:
                return False
            avail = allsets & ~banned
            be = -1
            bn = 999
            bbits = 0
            rel = 0
            u = unc
            while u:
                b = u & -u
                e = b.bit_length() - 1
                bits = coverbits[e] & avail
                rel |= coverbits[e]
                n = bits.bit_count()
                if n == 0:
                    return False
                if n < bn:
                    bn = n
                    be = e
                    bbits = bits
                    if n == 1:
                        break
                u ^= b
            if bn > 1:
                break
            # forced: take the only set covering be
            i = (bbits & -bbits).bit_length() - 1
            gw = 0.0
            for e in elems[i]:
                if unc >> e & 1:
                    we = lw[e]
                    gw += we
                    for s in cover[e]:
                        slack[s] += we
            unc &= ~masks[i]
            wsum -= gw
            rem -= 1
            banned |= 1 << i
        if depth <= 5 and rem > 2:
            # re-raise dual weights for this subproblem: banned sets and
            # covered elements free up slack the root weights cannot use
            lw = lw[:]
            u = unc
            while u:
                b = u & -u
                e = b.bit_length() - 1
                d = 1.0
                for j in cover[e]:
                    if not banned >> j & 1 and slack[j] < d:
                        d = slack[j]
                if d > 1e-12:
                    lw[e] += d
                    wsum += d
                    if wsum > rem + 1e-9:
                        return False
                    for j in cover[e]:
                        if not banned >> j & 1:
                            slack[j] -= d
                u ^= b
        if rem == 1:
            bits = bbits
            while bits:
                b = bits & -bits
                if unc & ~masks[b.bit_length() - 1] == 0:
                    return True
                bits ^= b
            return False
        key = (unc, banned & rel)
        prev = fail.get(key)
        if prev is not None and prev >= rem:
            return False
        # branch on sets covering be, with exclusion of earlier siblings
        cand = []
        bits = bbits
        while bits:
            b = bits & -bits
            i = b.bit_length() - 1
            gain = masks[i] & unc
            gw = 0.0
            for e in elems[i]:
                if unc >> e & 1:
                    gw += lw[e]
            cand.append((-gain.bit_count(), i, gw))
            bits ^= b
        cand.sort()
        excl = banned
        for _, i, gw in cand:
            cslack = slack[:]
            for e in elems[i]:
                if unc >> e & 1:
                    we = lw[e]
                    for s in cover[e]:
                        cslack[s] += we
            if dfs(unc & ~masks[i], rem - 1, excl | (1 << i), wsum - gw, lw, depth + 1, cslack):
                return True
            excl |= 1 << i
        if prev is None or rem > prev:
            fail[key] = rem
        return False

    root_slack = []
    for es in elems:
        s = 1.0
        for e in es:
            s -= w[e]
        root_slack.append(s)
    for k in range(lb, ub):
        if dfs(full, k, 0, wtot, w, 0, root_slack[:]):
            return k
    return ub

def main():
    idir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    odir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(idir)[0]
    fd = os.open(idir + "/" + name, os.O_RDONLY)
    data = os.read(fd, 1 << 24)
    os.close(fd)
    it = iter(map(int, data.split()))
    t = next(it)
    out = []
    for _ in range(t):
        U = next(it)
        M = next(it)
        masks = []
        for _ in range(M):
            k = next(it)
            m = 0
            for _ in range(k):
                m |= 1 << next(it)
            masks.append(m)
        out.append(str(solve_one(U, masks)))
    fd = os.open(odir + "/" + name[:-3] + ".out", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.write(fd, ("\n".join(out) + "\n").encode())
    os.close(fd)

main()
