from fractions import Fraction
from itertools import permutations
import json
import os


def mat_mul(A, B):
    n = len(A)
    m = len(B[0])
    k = len(B)
    return [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(m)] for i in range(n)]


def mat_T(A):
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def mat_det(A):
    n = len(A)
    M = [[Fraction(A[i][j]) for j in range(n)] for i in range(n)]
    det = Fraction(1)
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if M[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            return Fraction(0)
        if pivot != col:
            M[col], M[pivot] = M[pivot], M[col]
            det = -det
        pv = M[col][col]
        det *= pv
        for r in range(col + 1, n):
            factor = M[r][col] / pv
            for c in range(col, n):
                M[r][c] -= factor * M[col][c]
    return det


def mat_per(A):
    n = len(A)
    # Ryser's formula for exact permanent over Fraction (fast up to n <= 12)
    total = Fraction(0)
    for mask in range(1, 1 << n):
        bits = 0
        row_sums = [Fraction(0)] * n
        for j in range(n):
            if (mask >> j) & 1:
                bits += 1
                for i in range(n):
                    row_sums[i] += A[i][j]
        prod = Fraction(1)
        for s in row_sums:
            prod *= s
        if (n - bits) % 2 == 1:
            total -= prod
        else:
            total += prod
    return total


def vec_norm2(v):
    return sum(x * x for x in v)


def vec_dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def det2(u, v):
    return u[0] * v[1] - u[1] * v[0]


def kronecker_list(vecs):
    res = [Fraction(1)]
    for v in vecs:
        res = [a * b for a in res for b in v]
    return res


def output_state_vector(A, vecs):
    """Exact unnormalized |Psi(A, vecs)> in Q^{d^N}."""
    N = len(A)
    d = len(vecs[0])
    dim = d ** N
    out = [Fraction(0)] * dim
    for perm in permutations(range(N)):
        amp = Fraction(1)
        for r in range(N):
            amp *= A[r][perm[r]]
            if amp == 0:
                break
        if amp == 0:
            continue
        tens = kronecker_list([vecs[perm[r]] for r in range(N)])
        for idx in range(dim):
            out[idx] += amp * tens[idx]
    return out


def output_prob_exact(A, vecs, scale_sq=Fraction(1)):
    """Exact collision-free probability P(A/sqrt(scale_sq), normalized vecs)."""
    out = output_state_vector(A, vecs)
    num = vec_norm2(out)
    den = (scale_sq ** len(A))
    for v in vecs:
        den *= vec_norm2(v)
    return num / den


def givens_chain(m, c, s):
    W = [[Fraction(1 if i == j else 0) for j in range(m)] for i in range(m)]
    for k in range(m - 1):
        G = [[Fraction(1 if i == j else 0) for j in range(m)] for i in range(m)]
        G[k][k] = c
        G[k][k + 1] = -s
        G[k + 1][k] = s
        G[k + 1][k + 1] = c
        W = mat_mul(W, G)
    return W


def build_M4_scaled(c, s):
    """Returns M4 = sqrt(2) * U4(c, s) in M_4(Q), so M4^T M4 = 2 I_4."""
    z = Fraction(0)
    o = Fraction(1)
    return [
        [c, z, -o, -s],
        [s, o, z, c],
        [-c, z, -o, s],
        [-s, o, z, -c],
    ]


def build_M2m_scaled(W):
    """Returns M_{2m} = sqrt(2) * U_{2m}(W) in M_{2m}(Q), so M^T M = 2 I_{2m}."""
    m = len(W)
    z = Fraction(0)
    o = Fraction(1)
    M = [[z] * (2 * m) for _ in range(2 * m)]
    for k in range(m):
        for j in range(m):
            M[k][j] = W[k][j]
            M[m + k][j] = W[k][j]
        M[k][m + k] = -o
        M[m + k][m + k] = o
    return M


def build_MN_family2_scaled(N, c, s):
    """Returns M_N = sqrt(2) * U_N where U_N = (W_{N-3} (+) I_3)(U_4 (+) I_{N-4}).
    Wait: W_{N-3} acts on modes {0, 4, ..., N-1}, so rows {0, 4..N-1} have mixed factors.
    To stay purely over Q (no sqrt(2) mixing between U4 and I_{N-4}), keep exact scaling:
    Note: mode 0 of U4 has factor 1/sqrt(2), while modes 4..N-1 of I_{N-4} have factor 1.
    Instead, compute over Q(sqrt(2)) represented as exact pairs (a, b) = a + b*sqrt(2)!"""
    raise NotImplementedError


class QSqrt2:
    """Exact field Q(sqrt(2)) using Fraction pairs (a, b) representing a + b*sqrt(2)."""
    __slots__ = ("a", "b")

    def __init__(self, a, b=0):
        self.a = Fraction(a)
        self.b = Fraction(b)

    def __add__(self, other):
        if not isinstance(other, QSqrt2):
            other = QSqrt2(other)
        return QSqrt2(self.a + other.a, self.b + other.b)

    def __sub__(self, other):
        if not isinstance(other, QSqrt2):
            other = QSqrt2(other)
        return QSqrt2(self.a - other.a, self.b - other.b)

    def __neg__(self):
        return QSqrt2(-self.a, -self.b)

    def __mul__(self, other):
        if not isinstance(other, QSqrt2):
            other = QSqrt2(other)
        return QSqrt2(self.a * other.a + 2 * self.b * other.b, self.a * other.b + self.b * other.a)

    def __truediv__(self, other):
        if not isinstance(other, QSqrt2):
            other = QSqrt2(other)
        den = other.a * other.a - 2 * other.b * other.b
        return QSqrt2((self.a * other.a - 2 * self.b * other.b) / den, (self.b * other.a - self.a * other.b) / den)

    def __eq__(self, other):
        if not isinstance(other, QSqrt2):
            other = QSqrt2(other)
        return self.a == other.a and self.b == other.b

    def is_zero(self):
        return self.a == 0 and self.b == 0

    def sq(self):
        return self * self


def mat_mul_q2(A, B):
    n = len(A)
    m = len(B[0])
    k = len(B)
    res = []
    for i in range(n):
        row = []
        for j in range(m):
            acc = QSqrt2(0)
            for t in range(k):
                acc = acc + A[i][t] * B[t][j]
            row.append(acc)
        res.append(row)
    return res


def mat_det_q2(A):
    n = len(A)
    M = [[A[i][j] for j in range(n)] for i in range(n)]
    det = QSqrt2(1)
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if not M[r][col].is_zero():
                pivot = r
                break
        if pivot is None:
            return QSqrt2(0)
        if pivot != col:
            M[col], M[pivot] = M[pivot], M[col]
            det = -det
        pv = M[col][col]
        det = det * pv
        for r in range(col + 1, n):
            factor = M[r][col] / pv
            for c in range(col, n):
                M[r][c] = M[r][c] - factor * M[col][c]
    return det


def mat_per_q2(A):
    n = len(A)
    total = QSqrt2(0)
    for mask in range(1, 1 << n):
        bits = 0
        row_sums = [QSqrt2(0)] * n
        for j in range(n):
            if (mask >> j) & 1:
                bits += 1
                for i in range(n):
                    row_sums[i] = row_sums[i] + A[i][j]
        prod = QSqrt2(1)
        for s in row_sums:
            prod = prod * s
        if (n - bits) % 2 == 1:
            total = total - prod
        else:
            total = total + prod
    return total


def build_UN_q2(N, c, s):
    """Exact U_N in SO(N, Q(sqrt(2))) for Family II."""
    inv_s2 = QSqrt2(0, Fraction(1, 2))  # 1/sqrt(2) = (1/2)*sqrt(2)
    M4 = build_M4_scaled(c, s)
    U4_ext = [[QSqrt2(1 if i == j else 0) for j in range(N)] for i in range(N)]
    for i in range(4):
        for j in range(4):
            U4_ext[i][j] = QSqrt2(M4[i][j]) * inv_s2
    Wm = givens_chain(N - 3, c, s)
    W_ext = [[QSqrt2(1 if i == j else 0) for j in range(N)] for i in range(N)]
    idxs = [0] + list(range(4, N))
    for a, ia in enumerate(idxs):
        for b, ib in enumerate(idxs):
            W_ext[ia][ib] = QSqrt2(Wm[a][b])
    return mat_mul_q2(W_ext, U4_ext)


def output_prob_q2(U, vecs):
    """Exact probability over Q(sqrt(2)) (result is pure rational b=0!)."""
    N = len(U)
    d = len(vecs[0])
    dim = d ** N
    out = [QSqrt2(0)] * dim
    for perm in permutations(range(N)):
        amp = QSqrt2(1)
        for r in range(N):
            amp = amp * U[r][perm[r]]
            if amp.is_zero():
                break
        if amp.is_zero():
            continue
        tens = kronecker_list([vecs[perm[r]] for r in range(N)])
        for idx in range(dim):
            if tens[idx] != 0:
                out[idx] = out[idx] + amp * QSqrt2(tens[idx])
    num = QSqrt2(0)
    for x in out:
        num = num + x * x
    assert num.b == 0, f"Non-rational probability component: {num.b}"
    den = Fraction(1)
    for v in vecs:
        den *= vec_norm2(v)
    return num.a / den


def run_all_verifications():
    manifest = {}

    # === CHECK 1: Theorem 1 (Rank-1 Symmetric Projection Identity) ===
    A3_test = [
        [Fraction(2), Fraction(-1), Fraction(3)],
        [Fraction(1), Fraction(4), Fraction(-2)],
        [Fraction(-3), Fraction(2), Fraction(5)],
    ]
    v_test = [Fraction(1), Fraction(3)]
    phis_t1 = [
        [Fraction(1), Fraction(0)],
        [Fraction(1), Fraction(3)],
        [Fraction(2), Fraction(-1)],
    ]
    psi_t1 = output_state_vector(A3_test, phis_t1)
    v_tens = kronecker_list([v_test, v_test, v_test])
    lhs = vec_dot(v_tens, psi_t1)
    rhs = mat_per(A3_test) * vec_dot(v_test, phis_t1[0]) * vec_dot(v_test, phis_t1[1]) * vec_dot(v_test, phis_t1[2])
    assert lhs == rhs and lhs != 0 and mat_per(A3_test) != 0
    manifest["T1_sym_proj_check"] = {"lhs": str(lhs), "rhs": str(rhs), "per_A3": str(mat_per(A3_test))}

    # === CHECK 2: Theorem 3A (Family I, N=4 Pythagorean 3-4-5 Witness) ===
    c4, s4 = Fraction(4, 5), Fraction(3, 5)
    M4 = build_M4_scaled(c4, s4)
    MTM = mat_mul(mat_T(M4), M4)
    for i in range(4):
        for j in range(4):
            assert MTM[i][j] == (Fraction(2) if i == j else Fraction(0))
    assert mat_det(M4) == Fraction(4)  # det(sqrt(2)*U4) = 4 => det(U4) = 1
    assert mat_per(M4) == Fraction(0)
    M4_sq = [[x * x / Fraction(2) for x in row] for row in M4]
    p_dist_4 = mat_per(M4_sq)
    assert p_dist_4 == Fraction(337, 2500)

    v1 = [Fraction(1), Fraction(0)]
    v2 = [Fraction(1), Fraction(2)]
    v3 = [Fraction(1), Fraction(9)]
    v4 = [Fraction(1), Fraction(1)]
    vecs4 = [v1, v2, v3, v4]

    # Pairwise squared overlaps
    overlaps4 = {}
    for i in range(4):
        for j in range(i + 1, 4):
            ov2 = (vec_dot(vecs4[i], vecs4[j]) ** 2) / (vec_norm2(vecs4[i]) * vec_norm2(vecs4[j]))
            assert 0 < ov2 < 1
            overlaps4[f"{i+1},{j+1}"] = str(ov2)
    assert overlaps4 == {
        "1,2": "1/5",
        "1,3": "1/82",
        "1,4": "1/2",
        "2,3": "361/410",
        "2,4": "9/10",
        "3,4": "25/41",
    }

    # Exact cross-ratio kappa = det(v1,v3)*det(v4,v2) / (det(v4,v3)*det(v1,v2)) = 9/16 = tan^2(alpha)
    kappa4 = (det2(v1, v3) * det2(v4, v2)) / (det2(v4, v3) * det2(v1, v2))
    assert kappa4 == (s4 * s4) / (c4 * c4) == Fraction(9, 16)

    # Exact 24-permutation output probability = 0
    P4_zero = output_prob_exact(M4, vecs4, scale_sq=Fraction(2))
    assert P4_zero == Fraction(0)

    # Exact perturbation curve P4(delta) = delta^2 / (6250 * (delta^2 + 18*delta + 82))
    pert4 = {}
    for delta in [Fraction(-2), Fraction(-1), Fraction(1, 10), Fraction(1, 2), Fraction(1), Fraction(2)]:
        vp = [v1, v2, [Fraction(1), Fraction(9) + delta], v4]
        p_val = output_prob_exact(M4, vp, scale_sq=Fraction(2))
        p_pred = (delta * delta) / (Fraction(6250) * (delta * delta + 18 * delta + 82))
        assert p_val == p_pred and p_val > 0
        pert4[str(delta)] = str(p_val)

    # Anti-HOM check: make photons 1 and 4 completely indistinguishable (v4 = v1)
    P4_antihom = output_prob_exact(M4, [v1, v2, v3, v1], scale_sq=Fraction(2))
    assert P4_antihom == Fraction(3969, 256250)

    # GL(2, Q) invariance check: L = [[2, 1], [1, 3]]
    L = [[Fraction(2), Fraction(1)], [Fraction(1), Fraction(3)]]
    vecs4_L = [[L[0][0] * v[0] + L[0][1] * v[1], L[1][0] * v[0] + L[1][1] * v[1]] for v in vecs4]
    P4_GL2 = output_prob_exact(M4, vecs4_L, scale_sq=Fraction(2))
    assert P4_GL2 == Fraction(0)

    # Harmonic-MUB witness: cos^2(a)=2/3, sin^2(a)=1/3 => P_dist = 5/36, P = 0
    # Use scaled (c, s) = (sqrt(2), 1) with r = sqrt(3): verify exact algebraic identity
    # (2/3)*det((1,0),(1,1))*det((1,-1),(0,1)) - (1/3)*det((1,-1),(1,1))*det((1,0),(0,1))
    # = (2/3)*(1)*(1) - (1/3)*(2)*(1) = 0!
    hm_v = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)], [Fraction(1), Fraction(1)], [Fraction(1), Fraction(-1)]]
    hm_amp = Fraction(2, 3) * det2(hm_v[0], hm_v[2]) * det2(hm_v[3], hm_v[1]) - Fraction(1, 3) * det2(hm_v[3], hm_v[2]) * det2(hm_v[0], hm_v[1])
    assert hm_amp == Fraction(0)
    p_dist_harm = (Fraction(2, 3) ** 2 + Fraction(1, 3) ** 2) / Fraction(4)
    assert p_dist_harm == Fraction(5, 36)

    manifest["T3A_family1_N4"] = {
        "c": str(c4),
        "s": str(s4),
        "kappa": str(kappa4),
        "P_zero": str(P4_zero),
        "P_dist": str(p_dist_4),
        "overlaps_sq": overlaps4,
        "perturbation": pert4,
        "P_antihom_1eq4": str(P4_antihom),
        "P_GL2_transformed": str(P4_GL2),
        "harmonic_P_dist": str(p_dist_harm),
    }

    # === CHECK 3: Theorem 3B (Family II, Connected U_N in SO(N) for N = 4, 5, 6, 7) ===
    fam2 = {}
    hessenberg_345 = {}
    for m in range(1, 7):
        Wm = givens_chain(m, c4, s4)
        WTW = mat_mul(mat_T(Wm), Wm)
        for i in range(m):
            for j in range(m):
                assert WTW[i][j] == (Fraction(1) if i == j else Fraction(0))
        assert mat_det(Wm) == Fraction(1)
        per_W = mat_per(Wm)
        per_Wsq = mat_per([[x * x for x in row] for row in Wm])
        assert per_W == Fraction(7, 25) ** (m - 1)
        assert per_Wsq == Fraction(337, 625) ** (m - 1)
        hessenberg_345[str(m)] = {"per_W": str(per_W), "per_W_sq": str(per_Wsq)}

    for N in [4, 5, 6, 7]:
        UN = build_UN_q2(N, c4, s4)
        UN_T = [[UN[j][i] for j in range(N)] for i in range(N)]
        prod = mat_mul_q2(UN_T, UN)
        for i in range(N):
            for j in range(N):
                assert prod[i][j] == QSqrt2(1 if i == j else 0)
        assert mat_det_q2(UN) == QSqrt2(1)
        assert mat_per_q2(UN) == QSqrt2(0)
        UN_sq = [[x.sq() for x in row] for row in UN]
        for row in UN_sq:
            for x in row:
                assert x.b == 0
        UN_sq_rat = [[x.a for x in row] for row in UN_sq]
        p_dist_N = mat_per(UN_sq_rat)
        expected_pdist = Fraction(1, 4) * (Fraction(337, 625) ** (N - 3))
        assert p_dist_N == expected_pdist
        fam2[str(N)] = {"P_dist": str(p_dist_N), "per_UN": "0", "det_UN": "1"}

    # Exact full 120-permutation verification for (N=5, r=3) pure AND mixed state!
    U5 = build_UN_q2(5, c4, s4)
    vecs5_zero = [
        [Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(1), Fraction(2), Fraction(0)],
        [Fraction(1), Fraction(9), Fraction(0)],
        [Fraction(1), Fraction(1), Fraction(0)],
        [Fraction(1), Fraction(3), Fraction(1)],
    ]
    # Check all 10 pairwise overlaps strictly in (0, 1)
    ov5 = []
    for i in range(5):
        for j in range(i + 1, 5):
            o2 = (vec_dot(vecs5_zero[i], vecs5_zero[j]) ** 2) / (vec_norm2(vecs5_zero[i]) * vec_norm2(vecs5_zero[j]))
            assert 0 < o2 < 1
            ov5.append(o2)
    P5_zero = output_prob_q2(U5, vecs5_zero)
    assert P5_zero == Fraction(0)

    pert5 = {}
    for delta in [Fraction(-1), Fraction(1, 2), Fraction(1)]:
        vp5 = [
            [Fraction(1), Fraction(0), Fraction(0)],
            [Fraction(1), Fraction(2), Fraction(0)],
            [Fraction(1), Fraction(9) + delta, Fraction(0)],
            [Fraction(1), Fraction(1), Fraction(0)],
            [Fraction(1), Fraction(3), Fraction(1)],
        ]
        p5_val = output_prob_q2(U5, vp5)
        p5_pred = (Fraction(2267) * delta * delta) / (Fraction(42968750) * (delta * delta + 18 * delta + 82))
        assert p5_val == p5_pred and p5_val > 0
        pert5[str(delta)] = str(p5_val)

    # Mixed state check at N=5 in C^4: rho_5 = (1/2)|e_3><e_3| + (1/2)|e_4><e_4| (disjoint supports!)
    v5_m1 = [
        [Fraction(1), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(1), Fraction(2), Fraction(0), Fraction(0)],
        [Fraction(1), Fraction(9), Fraction(0), Fraction(0)],
        [Fraction(1), Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(1), Fraction(0)],
    ]
    v5_m2 = v5_m1[:-1] + [[Fraction(0), Fraction(0), Fraction(0), Fraction(1)]]
    assert output_prob_q2(U5, v5_m1) == Fraction(0)
    assert output_prob_q2(U5, v5_m2) == Fraction(0)

    # Exact five-photon Stage-2 average identity
    avg5 = Fraction(337, 625) - Fraction(288, 625) * Fraction(10, 22)
    assert avg5 == Fraction(2267, 6875)

    # Exact strict-partial-indistinguishability check across all (N, r):
    # r = 2 for N = 4..12 (explicitly including N=10, r=2) and 3 <= r <= N-2 for N = 5..10
    def family2_vectors(N_val, r_val):
        vecs = [
            [Fraction(1)] + [Fraction(0)] * (r_val - 1),
            [Fraction(1), Fraction(2)] + [Fraction(0)] * (r_val - 2),
            [Fraction(1), Fraction(9)] + [Fraction(0)] * (r_val - 2),
            [Fraction(1), Fraction(1)] + [Fraction(0)] * (r_val - 2),
        ]
        for a in range(5, N_val + 1):
            if r_val == 2:
                vecs.append([Fraction(1), Fraction(a + 5)])
            else:
                v = [Fraction(0)] * r_val
                v[0] = Fraction(1)
                v[1] = Fraction(a - 2)
                v[min(a - 2, r_val) - 1] += Fraction(1)
                vecs.append(v)
        return vecs

    checked_pairs_Nr = 0
    for N_val in range(4, 13):
        r_max = 2 if N_val > 10 else N_val - 2
        for r_val in range(2, r_max + 1):
            vecs_Nr = family2_vectors(N_val, r_val)
            assert len(vecs_Nr) == N_val
            for i in range(N_val):
                for j in range(i + 1, N_val):
                    o2 = (vec_dot(vecs_Nr[i], vecs_Nr[j]) ** 2) / (vec_norm2(vecs_Nr[i]) * vec_norm2(vecs_Nr[j]))
                    assert 0 < o2 < 1, f"Failed strict partial at N={N_val}, r={r_val}, pair=({i},{j})"
            checked_pairs_Nr += 1
    assert checked_pairs_Nr == 30  # 1+2+3+4+5+6+7 (N=4..10) + 1 (N=11,r=2) + 1 (N=12,r=2)

    manifest["T3B_family2_all_N"] = {
        "hessenberg_345": hessenberg_345,
        "UN_table": fam2,
        "N5_r3_P_zero": str(P5_zero),
        "N5_r3_perturbation": pert5,
        "N5_r3_min_ov2": str(min(ov5)),
        "N5_r3_max_ov2": str(max(ov5)),
        "N5_mixed_disjoint_P_zero": "0",
    }

    # === CHECK 4: Theorem 3C (Family III, Genuinely Collective U_{2m}(W)) ===
    # 4a. m=3 (N=6) fully-dense rational circulant W3 in SO(3, Q)
    W3 = [
        [Fraction(3, 7), Fraction(-2, 7), Fraction(6, 7)],
        [Fraction(6, 7), Fraction(3, 7), Fraction(-2, 7)],
        [Fraction(-2, 7), Fraction(6, 7), Fraction(3, 7)],
    ]
    W3TW3 = mat_mul(mat_T(W3), W3)
    for i in range(3):
        for j in range(3):
            assert W3TW3[i][j] == (Fraction(1) if i == j else Fraction(0))
    assert mat_det(W3) == Fraction(1)
    M6 = build_M2m_scaled(W3)
    M6TM6 = mat_mul(mat_T(M6), M6)
    for i in range(6):
        for j in range(6):
            assert M6TM6[i][j] == (Fraction(2) if i == j else Fraction(0))
    assert mat_det(M6) == Fraction(8)  # det(sqrt(2)*U6) = 8 => det(U6) = 1
    assert mat_per(M6) == Fraction(0)
    M6_sq = [[x * x / Fraction(2) for x in row] for row in M6]
    p_dist_6 = mat_per(M6_sq)
    assert p_dist_6 == Fraction(51337, 941192)
    assert p_dist_6 == Fraction(1, 8) * mat_per([[x * x for x in row] for row in W3])

    xs6 = [Fraction(0), Fraction(1), Fraction(2)]
    ys6 = [Fraction(3), Fraction(5), Fraction(57, 44)]
    vecs6 = [[Fraction(1), x] for x in xs6] + [[Fraction(1), y] for y in ys6]
    # Check all 15 pairwise overlaps strictly in (0, 1)
    ov6 = []
    for i in range(6):
        for j in range(i + 1, 6):
            o2 = (vec_dot(vecs6[i], vecs6[j]) ** 2) / (vec_norm2(vecs6[i]) * vec_norm2(vecs6[j]))
            assert 0 < o2 < 1
            ov6.append(o2)
    # Check all 6 permutation terms of W3 * D are strictly nonzero and sum to 0
    WD3 = [[W3[k][j] * (ys6[k] - xs6[j]) for j in range(3)] for k in range(3)]
    terms6 = [WD3[0][p[0]] * WD3[1][p[1]] * WD3[2][p[2]] for p in permutations(range(3))]
    assert all(t != 0 for t in terms6)
    assert sum(terms6) == Fraction(0)
    # Exhaustive check of all 2^6 - 2 = 62 nonempty proper subsets of terms6
    for mask in range(1, (1 << 6) - 1):
        sub_sum = Fraction(0)
        for idx in range(6):
            if mask & (1 << idx):
                sub_sum += terms6[idx]
        assert sub_sum != Fraction(0), f"Unexpected zero proper subset mask={mask}"
    # Full 720-permutation verification of P6 = 0!
    P6_zero = output_prob_exact(M6, vecs6, scale_sq=Fraction(2))
    assert P6_zero == Fraction(0)
    # Perturbed y2 = 57/44 + 1
    vecs6_pert = vecs6[:-1] + [[Fraction(1), Fraction(57, 44) + Fraction(1)]]
    P6_pert = output_prob_exact(M6, vecs6_pert, scale_sq=Fraction(2))
    WD3_pert = [[W3[k][j] * ((ys6[k] + (1 if k == 2 else 0)) - xs6[j]) for j in range(3)] for k in range(3)]
    norm_prod6_pert = Fraction(1)
    for v in vecs6_pert:
        norm_prod6_pert *= vec_norm2(v)
    P6_pert_pred = (mat_per(WD3_pert) ** 2) / (Fraction(8) * norm_prod6_pert)
    assert P6_pert == P6_pert_pred and P6_pert > 0

    # 4b. All-m (m = 2..7) Hessenberg Givens chain (5, 12, 13) with Mobius contraction proof!
    c13, s13 = Fraction(12, 13), Fraction(5, 13)
    fam3_allm = {}
    for m in range(2, 8):
        Wm = givens_chain(m, c13, s13)
        per_W = mat_per(Wm)
        per_Wsq = mat_per([[x * x for x in row] for row in Wm])
        assert per_W == Fraction(119, 169) ** (m - 1)
        assert per_Wsq == Fraction(21361, 28561) ** (m - 1)

        xs = [Fraction(j) for j in range(m)]
        ys = [Fraction(3 * m) + Fraction(k, m) for k in range(m - 1)]
        # Run exact Mobius recursion
        B = Fraction(1)
        r_val = ys[0]
        assert Fraction(3 * m - 1) < r_val < Fraction(3 * m + 2)
        for k in range(2, m):
            yk = ys[k - 1]
            xk = xs[k - 2]
            B_new = B * (c13 * c13 * (r_val - xk) - s13 * s13 * (yk - xk))
            A_new = B * (c13 * c13 * yk * (r_val - xk) - s13 * s13 * (yk - xk) * r_val)
            assert B_new > 0
            r_new = A_new / B_new
            assert abs(r_new - yk) < Fraction(1)
            assert Fraction(3 * m - 1) < r_new < Fraction(3 * m + 2)
            B, r_val = B_new, r_new
        xm1, xm2 = xs[m - 1], xs[m - 2]
        Q_xm2 = B * (r_val - xm2)
        Q_xm1 = B * (r_val - xm1)
        assert Q_xm2 > Q_xm1 > 0
        y_last = (c13 * c13 * xm1 * Q_xm2 - s13 * s13 * xm2 * Q_xm1) / (c13 * c13 * Q_xm2 - s13 * s13 * Q_xm1)
        assert Fraction(m - 1) < y_last < Fraction(3 * m)
        ys_full = ys + [y_last]
        # Verify exact matrix permanent per(Wm * D) == 0!
        WD = [[Wm[k][j] * (ys_full[k] - xs[j]) for j in range(m)] for k in range(m)]
        assert mat_per(WD) == Fraction(0)
        # Count nonzero permutation terms (for m <= 6 enumerate directly)
        nz_terms = 0
        if m <= 6:
            for p in permutations(range(m)):
                t = Fraction(1)
                for k in range(m):
                    t *= WD[k][p[k]]
                    if t == 0:
                        break
                if t != 0:
                    nz_terms += 1
            assert nz_terms == (1 << (m - 1))
        p_dist_2m = per_Wsq / (Fraction(2) ** m)
        fam3_allm[str(m)] = {
            "N": 2 * m,
            "y_last": str(y_last),
            "r_final": str(r_val),
            "P_dist": str(p_dist_2m),
            "nonzero_terms": nz_terms if m <= 6 else (1 << (m - 1)),
        }

    # Regression check: m=11 (N=22) fixed-slope Hessenberg W_11* has a 57-term canceling proper subset
    masks_n22 = [
        23, 31, 47, 51, 79, 83, 91, 92, 94, 103,
        117, 118, 125, 126, 143, 150, 151, 155,
        173, 179, 181, 183, 185, 205, 215, 217,
        218, 221, 230, 245, 307, 311, 341, 347,
        362, 369, 376, 391, 393, 398, 403, 405,
        409, 413, 422, 426, 436, 451, 460, 462,
        465, 467, 468, 476, 481, 498, 500,
    ]
    assert len(set(masks_n22)) == 57
    vals_n22 = []
    for h in masks_n22:
        perm = list(range(10))
        for j in range(8, -1, -1):
            if h & (1 << j):
                perm[j], perm[j + 1] = perm[j + 1], perm[j]
        bits = h.bit_count()
        prod_factor = 1
        for i_idx in range(10):
            prod_factor *= (363 + i_idx - 11 * perm[i_idx])
        val = (144 ** (9 - bits)) * ((-25) ** bits) * prod_factor
        assert val != 0
        vals_n22.append(val)
    assert sum(vals_n22) == 0

    manifest["T3C_family3_collective"] = {
        "N6_circulant_P_zero": str(P6_zero),
        "N6_circulant_P_dist": str(p_dist_6),
        "N6_circulant_terms": [str(t) for t in terms6],
        "N6_circulant_P_pert_delta1": str(P6_pert),
        "N6_min_ov2": str(min(ov6)),
        "N6_max_ov2": str(max(ov6)),
        "N6_circulant_nonzero_proper_subsets": 62,
        "N22_hessenberg_proper_subset_regression_size": 57,
        "all_m_hessenberg_5_12_13": fam3_allm,
    }

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "manifest.json")
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print("VERIFY_ZERO_FLOAT_ALL_PASS")
    print("Manifest written to", out_path)


if __name__ == "__main__":
    run_all_verifications()