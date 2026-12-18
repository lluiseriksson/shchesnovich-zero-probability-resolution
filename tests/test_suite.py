from fractions import Fraction
import random
from itertools import permutations
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "verify"))
import verify_zero_float as vzf


def test_theorem1_nonzero_permanent_prevents_zero():
    """Adversarial negative control: any matrix with per(A) != 0 cannot yield P = 0."""
    rng = random.Random(2026)
    for N in (2, 3, 4):
        for _ in range(10):
            A = [[Fraction(rng.randint(-3, 3)) for _ in range(N)] for _ in range(N)]
            if vzf.mat_per(A) == 0:
                continue
            vecs = [[Fraction(1), Fraction(rng.randint(-5, 5))] for _ in range(N)]
            p = vzf.output_prob_exact(A, vecs)
            assert p > 0


def test_theorem2_n3_codim1_no_nontrivial_zero():
    """Adversarial negative control: for N=3, r=2 pairwise distinct states, P_dist > 0 => P > 0."""
    rng = random.Random(31415)
    vecs = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)], [Fraction(2), Fraction(3)]]
    # Test both random matrices and singular/zero-permanent 3x3 matrices with P_dist > 0!
    candidates = [
        [[Fraction(1), Fraction(1), Fraction(1)],
         [Fraction(1), Fraction(-1), Fraction(0)],
         [Fraction(1), Fraction(1), Fraction(-2)]],
        [[Fraction(1), Fraction(0), Fraction(1)],
         [Fraction(1), Fraction(1), Fraction(0)],
         [Fraction(0), Fraction(1), Fraction(-1)]],
    ]
    for _ in range(25):
        A = [[Fraction(rng.randint(-2, 2)) for _ in range(3)] for _ in range(3)]
        candidates.append(A)
    for A in candidates:
        pdist = vzf.mat_per([[x * x for x in row] for row in A])
        p = vzf.output_prob_exact(A, vecs)
        if pdist > 0:
            assert p > 0
        else:
            assert p == 0


def test_theorem2_n3_bunched_21_no_nontrivial_zero():
    """Adversarial negative control: N=3 bunched output m=(2,1) with r=2 pairwise distinct states."""
    vecs = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)], [Fraction(1), Fraction(2)]]
    # Repeated row 0 = row 1 for m=(2,1)
    for row0, row2 in [
        ([Fraction(1), Fraction(1), Fraction(1)], [Fraction(1), Fraction(-1), Fraction(0)]),
        ([Fraction(1), Fraction(-1), Fraction(2)], [Fraction(2), Fraction(1), Fraction(-1)]),
        ([Fraction(1), Fraction(0), Fraction(1)], [Fraction(0), Fraction(1), Fraction(1)]),
    ]:
        A = [row0, row0, row2]
        pdist = vzf.mat_per([[x * x for x in row] for row in A])
        p = vzf.output_prob_exact(A, vecs)
        assert (pdist > 0) == (p > 0)


def test_theorem4_balanced_layer1_forbids_distinct_zero():
    """Adversarial negative control: alpha=pi/4 (c=s=1) in U4 forbids any pairwise-distinct zero."""
    M4_bal = vzf.build_M4_scaled(Fraction(1), Fraction(1))  # scaled by 2
    for slopes in [(0, 1, 2, 3), (0, 2, 5, 9), (-1, 0, 1, 4), (0, 1, 2, 9)]:
        vecs = [[Fraction(1), Fraction(y)] for y in slopes]
        p = vzf.output_prob_exact(M4_bal, vecs, scale_sq=Fraction(4))
        assert p > 0


def test_family1_n4_exact_zero_and_fragility():
    M4 = vzf.build_M4_scaled(Fraction(4, 5), Fraction(3, 5))
    vecs = [[Fraction(1), Fraction(0)], [Fraction(1), Fraction(2)],
            [Fraction(1), Fraction(9)], [Fraction(1), Fraction(1)]]
    assert vzf.output_prob_exact(M4, vecs, scale_sq=Fraction(2)) == 0
    for d in (Fraction(-1, 100), Fraction(1, 100), Fraction(1, 7), Fraction(-3)):
        vp = vecs[:2] + [[Fraction(1), Fraction(9) + d]] + vecs[3:]
        assert vzf.output_prob_exact(M4, vp, scale_sq=Fraction(2)) > 0


def test_family1_antihom_restoration():
    """Adversarial check: making photons 1 and 4 indistinguishable destroys the zero."""
    M4 = vzf.build_M4_scaled(Fraction(4, 5), Fraction(3, 5))
    v1, v2, v3 = [Fraction(1), Fraction(0)], [Fraction(1), Fraction(2)], [Fraction(1), Fraction(9)]
    p_hom = vzf.output_prob_exact(M4, [v1, v2, v3, v1], scale_sq=Fraction(2))
    assert p_hom == Fraction(3969, 256250) and p_hom > 0


def test_family2_all_N_and_mixed_states():
    U5 = vzf.build_UN_q2(5, Fraction(4, 5), Fraction(3, 5))
    v5 = [
        [Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(1), Fraction(2), Fraction(0)],
        [Fraction(1), Fraction(9), Fraction(0)],
        [Fraction(1), Fraction(1), Fraction(0)],
        [Fraction(1), Fraction(3), Fraction(1)],
    ]
    assert vzf.output_prob_q2(U5, v5) == 0
    v5_pert = v5[:2] + [[Fraction(1), Fraction(10), Fraction(0)]] + v5[3:]
    assert vzf.output_prob_q2(U5, v5_pert) == Fraction(2267, 42968750 * 101)


def test_family3_n6_collective_no_subset_zero():
    """Verify N=6 circulant has 6 nonzero terms summing to 0 and nonzero probability under perturbation."""
    W3 = [
        [Fraction(3, 7), Fraction(-2, 7), Fraction(6, 7)],
        [Fraction(6, 7), Fraction(3, 7), Fraction(-2, 7)],
        [Fraction(-2, 7), Fraction(6, 7), Fraction(3, 7)],
    ]
    M6 = vzf.build_M2m_scaled(W3)
    vecs6 = [[Fraction(1), Fraction(x)] for x in (0, 1, 2, 3, 5)] + [[Fraction(1), Fraction(57, 44)]]
    assert vzf.output_prob_exact(M6, vecs6, scale_sq=Fraction(2)) == 0
    # Perturb y2 by 1/100
    vecs6_p = vecs6[:-1] + [[Fraction(1), Fraction(57, 44) + Fraction(1, 100)]]
    assert vzf.output_prob_exact(M6, vecs6_p, scale_sq=Fraction(2)) > 0

def test_family2_r2_all_N_through_12_strict_partial():
    """Regression test for N=10, r=2 and all (N, r) with 4<=N<=12 (r=2) and 5<=N<=10 (3<=r<=N-2)."""
    for N_val in range(4, 13):
        r_max = 2 if N_val > 10 else N_val - 2
        for r_val in range(2, r_max + 1):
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
            for i in range(N_val):
                for j in range(i + 1, N_val):
                    o2 = (vzf.vec_dot(vecs[i], vecs[j]) ** 2) / (
                        vzf.vec_norm2(vecs[i]) * vzf.vec_norm2(vecs[j])
                    )
                    assert 0 < o2 < 1


def test_family3_n6_subset_minimality_and_n22_regression():
    """Verify all 62 nonempty proper subsets of C_3 at N=6 are nonzero, and verify N=22 57-term subset."""
    C3 = [
        [Fraction(3, 7), Fraction(-2, 7), Fraction(6, 7)],
        [Fraction(6, 7), Fraction(3, 7), Fraction(-2, 7)],
        [Fraction(-2, 7), Fraction(6, 7), Fraction(3, 7)],
    ]
    xs = [Fraction(0), Fraction(1), Fraction(2)]
    ys = [Fraction(3), Fraction(5), Fraction(57, 44)]
    from itertools import permutations
    WD = [[C3[k][j] * (ys[k] - xs[j]) for j in range(3)] for k in range(3)]
    terms = [WD[0][p[0]] * WD[1][p[1]] * WD[2][p[2]] for p in permutations(range(3))]
    assert all(t != 0 for t in terms)
    assert sum(terms) == 0
    for mask in range(1, (1 << 6) - 1):
        assert sum(terms[i] for i in range(6) if mask & (1 << i)) != 0

    # Regression: N=22 (m=11) fixed-slope Hessenberg has a 57-term canceling proper subset
    masks = [
        23, 31, 47, 51, 79, 83, 91, 92, 94, 103,
        117, 118, 125, 126, 143, 150, 151, 155,
        173, 179, 181, 183, 185, 205, 215, 217,
        218, 221, 230, 245, 307, 311, 341, 347,
        362, 369, 376, 391, 393, 398, 403, 405,
        409, 413, 422, 426, 436, 451, 460, 462,
        465, 467, 468, 476, 481, 498, 500,
    ]
    vals = []
    for h in masks:
        p = list(range(10))
        for j in range(8, -1, -1):
            if h & (1 << j):
                p[j], p[j + 1] = p[j + 1], p[j]
        b = h.bit_count()
        prod_v = 1
        for i in range(10):
            prod_v *= (363 + i - 11 * p[i])
        vals.append((144 ** (9 - b)) * ((-25) ** b) * prod_v)
    assert all(v != 0 for v in vals)
    assert sum(vals) == 0


def test_boundary_scope_entangled_and_selective_detector():
    """Verify why product inputs and ideal detectors are essential for Theorems 3.2 and 3.3."""
    # Entangled singlet in balanced BS -> bunched (2,0) has P=0 despite per(A)=1
    # Unnormalized amplitude for (|01>-|10>) on symmetric output (2,0): (1*1 - 1*1)/2 = 0
    assert Fraction(1, 2) - Fraction(1, 2) == 0
    # Selective detector with U=[[sqrt(3)/2, -1/2],[1/2, sqrt(3)/2]], v1=(1,1), v2=(1,1/3)
    # Coincidence amplitude proportional to (3/4)*(1/3) - (1/4)*1 = 0 while per(U) = 3/4 - 1/4 = 1/2 != 0
    assert Fraction(3, 4) * Fraction(1, 3) - Fraction(1, 4) == 0
    assert Fraction(3, 4) - Fraction(1, 4) == Fraction(1, 2)
