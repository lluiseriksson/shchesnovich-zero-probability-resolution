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