import json
import os
from itertools import permutations
import mpmath as mp

mp.mp.dps = 60


def mp_kron(vecs):
    res = [mp.mpf(1)]
    for v in vecs:
        res = [a * b for a in res for b in v]
    return res


def mp_prob(U, vecs):
    N = len(U)
    d = len(vecs[0])
    dim = d ** N
    out = [mp.mpf(0)] * dim
    for perm in permutations(range(N)):
        amp = mp.mpf(1)
        for r in range(N):
            amp *= U[r][perm[r]]
            if amp == 0:
                break
        if amp == 0:
            continue
        tens = mp_kron([vecs[perm[r]] for r in range(N)])
        for idx in range(dim):
            out[idx] += amp * tens[idx]
    num = sum(x * x for x in out)
    den = mp.mpf(1)
    for v in vecs:
        den *= sum(x * x for x in v)
    return num / den


def mp_per(M):
    n = len(M)
    total = mp.mpf(0)
    for mask in range(1, 1 << n):
        bits = 0
        row_sums = [mp.mpf(0)] * n
        for j in range(n):
            if (mask >> j) & 1:
                bits += 1
                for i in range(n):
                    row_sums[i] += M[i][j]
        prod = mp.mpf(1)
        for s in row_sums:
            prod *= s
        total = total - prod if (n - bits) % 2 == 1 else total + prod
    return total


def main():
    tol = mp.mpf("1e-50")
    s2 = mp.sqrt(2)
    c4, s4 = mp.mpf(4) / 5, mp.mpf(3) / 5

    # 1. N=4 Family I continuous-angle & 3-4-5 witness at 60-digit precision
    U4 = [
        [c4 / s2, mp.mpf(0), -1 / s2, -s4 / s2],
        [s4 / s2, 1 / s2, mp.mpf(0), c4 / s2],
        [-c4 / s2, mp.mpf(0), -1 / s2, s4 / s2],
        [-s4 / s2, 1 / s2, mp.mpf(0), -c4 / s2],
    ]
    # Check orthogonality U4^T U4 = I_4
    for i in range(4):
        for j in range(4):
            val = sum(U4[k][i] * U4[k][j] for k in range(4))
            assert abs(val - (1 if i == j else 0)) < tol
    # Check P_dist = 337/2500
    U4_sq = [[x * x for x in row] for row in U4]
    assert abs(mp_per(U4_sq) - mp.mpf(337) / 2500) < tol

    # Exact zero at v1=(1,0), v2=(1,2), v3=(1,9), v4=(1,1)
    vecs4 = [[mp.mpf(1), mp.mpf(0)], [mp.mpf(1), mp.mpf(2)], [mp.mpf(1), mp.mpf(9)], [mp.mpf(1), mp.mpf(1)]]
    assert abs(mp_prob(U4, vecs4)) < tol

    # Continuous-angle check on irrational angles (theta_1=0.1, theta_4=0.4, theta_2=0.9, theta_3=1.3)
    t1, t4, t2, t3 = mp.mpf("0.1"), mp.mpf("0.4"), mp.mpf("0.9"), mp.mpf("1.3")
    kap = (mp.sin(t3 - t1) * mp.sin(t2 - t4)) / (mp.sin(t3 - t4) * mp.sin(t2 - t1))
    alpha = mp.atan(mp.sqrt(kap))
    ca, sa = mp.cos(alpha), mp.sin(alpha)
    U4_irr = [
        [ca / s2, mp.mpf(0), -1 / s2, -sa / s2],
        [sa / s2, 1 / s2, mp.mpf(0), ca / s2],
        [-ca / s2, mp.mpf(0), -1 / s2, sa / s2],
        [-sa / s2, 1 / s2, mp.mpf(0), -ca / s2],
    ]
    vecs_irr = [[mp.cos(t), mp.sin(t)] for t in (t1, t2, t3, t4)]
    assert abs(mp_prob(U4_irr, vecs_irr)) < tol
    # Perturb t3 by 1e-12 -> P > 0 at 60-digit precision (no float64 underflow!)
    eps = mp.mpf("1e-12")
    vecs_irr_p = [[mp.cos(t), mp.sin(t)] for t in (t1, t2, t3 + eps, t4)]
    p_eps = mp_prob(U4_irr, vecs_irr_p)
    amp_pred = (ca * ca * mp.sin(t3 + eps - t1) * mp.sin(t2 - t4) - sa * sa * mp.sin(t3 + eps - t4) * mp.sin(t2 - t1))
    assert abs(p_eps - amp_pred * amp_pred / 4) < tol and p_eps > mp.mpf("1e-28")

    # Harmonic-MUB witness: cos(a)=sqrt(2/3), sin(a)=1/sqrt(3)
    ch, sh = mp.sqrt(mp.mpf(2) / 3), 1 / mp.sqrt(3)
    U4_h = [
        [ch / s2, mp.mpf(0), -1 / s2, -sh / s2],
        [sh / s2, 1 / s2, mp.mpf(0), ch / s2],
        [-ch / s2, mp.mpf(0), -1 / s2, sh / s2],
        [-sh / s2, 1 / s2, mp.mpf(0), -ch / s2],
    ]
    vh = [[mp.mpf(1), mp.mpf(0)], [mp.mpf(0), mp.mpf(1)], [mp.mpf(1), mp.mpf(1)], [mp.mpf(1), mp.mpf(-1)]]
    assert abs(mp_prob(U4_h, vh)) < tol
    assert abs(mp_per([[x * x for x in row] for row in U4_h]) - mp.mpf(5) / 36) < tol

    # 2. N=6 circulant witness at 60 digits
    W3 = [
        [mp.mpf(3) / 7, mp.mpf(-2) / 7, mp.mpf(6) / 7],
        [mp.mpf(6) / 7, mp.mpf(3) / 7, mp.mpf(-2) / 7],
        [mp.mpf(-2) / 7, mp.mpf(6) / 7, mp.mpf(3) / 7],
    ]
    U6 = [[mp.mpf(0)] * 6 for _ in range(6)]
    for k in range(3):
        for j in range(3):
            U6[k][j] = W3[k][j] / s2
            U6[3 + k][j] = W3[k][j] / s2
        U6[k][3 + k] = -1 / s2
        U6[3 + k][3 + k] = 1 / s2
    vecs6 = [[mp.mpf(1), mp.mpf(x)] for x in (0, 1, 2, 3, 5)] + [[mp.mpf(1), mp.mpf(57) / 44]]
    assert abs(mp_prob(U6, vecs6)) < tol
    assert abs(mp_per([[x * x for x in row] for row in U6]) - mp.mpf(51337) / 941192) < tol

    # 3. Cross-check decimal expansions in manifest
    mpath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "manifest.json")
    manifest = json.load(open(mpath))
    assert abs(mp.mpf(337) / 2500 - mp.mpf("0.1348")) < tol
    assert abs(mp.mpf(3969) / 256250 - mp.mpf("0.01548878048780487804878048780487804878048780487804878")) < mp.mpf("1e-45")
    assert manifest["T3A_family1_N4"]["P_dist"] == "337/2500"
    print("HP_ALL_PASS")


if __name__ == "__main__":
    main()