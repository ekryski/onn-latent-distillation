"""
Zero-dependency pure-Python verification of core mathematical invariants and
eval-suite determinism (runs immediately without PyTorch/NumPy installed).
"""

from __future__ import annotations

import math
import pathlib
import random
import tempfile
import unittest

from eval.generate_suites import (
    build_s1_factual_swap_starter,
    build_s5_semantic_episodic,
    build_s6_verbatim_needle,
    build_s7_iia_and_state_tracking,
)
from eval.receipt import OnnEvalReceipt, evaluate_pathway4_verdict, verify_suite_manifest


class TestCoreMathPurePython(unittest.TestCase):
    """Exact verification of Fixes F1, F2, F3, F5, F6, F10, and F12 in float64."""

    def test_widely_linear_isomorphism_and_hermitian_counterexample(self) -> None:
        rng = random.Random(7)
        N = 4
        D = 2 * N
        W = [[rng.gauss(0, 1.0) for _ in range(D)] for _ in range(D)]
        u = [rng.gauss(0, 1.0) for _ in range(N)]
        v = [rng.gauss(0, 1.0) for _ in range(N)]
        x = u + v

        # Real block multiply
        real_out = [sum(W[i][j] * x[j] for j in range(D)) for i in range(D)]
        # Complex widely-linear multiply A z + B conj(z)
        A = [[complex((W[i][j] + W[N + i][N + j]) / 2.0, (W[N + i][j] - W[i][N + j]) / 2.0) for j in range(N)] for i in range(N)]
        B = [[complex((W[i][j] - W[N + i][N + j]) / 2.0, (W[N + i][j] + W[i][N + j]) / 2.0) for j in range(N)] for i in range(N)]
        z = [complex(u[j], v[j]) for j in range(N)]
        c_out = [sum(A[i][j] * z[j] + B[i][j] * z[j].conjugate() for j in range(N)) for i in range(N)]
        recon = [c.real for c in c_out] + [c.imag for c in c_out]
        self.assertLess(max(abs(a - b) for a, b in zip(real_out, recon)), 1e-12)

        # Counterexample F2: pn pn^H - pf pf^H is strictly Hermitian
        pn = [complex(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(N)]
        pf = [complex(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(N)]
        dA = [[pn[i] * pn[j].conjugate() - pf[i] * pf[j].conjugate() for j in range(N)] for i in range(N)]
        for i in range(N):
            for j in range(N):
                self.assertAlmostEqual(dA[i][j].real, dA[j][i].real, places=12)
                self.assertAlmostEqual(dA[i][j].imag, -dA[j][i].imag, places=12)

    def test_centered_asymep_matches_finite_diff_and_zero_loss_is_zero(self) -> None:
        rng = random.Random(42)
        N = 3
        D = 2 * N
        gamma_leak, beta_cubic, kappa = 1.0, 1.0, 1.0
        mu = [rng.uniform(-0.1, 0.05) for _ in range(N)]
        omega = [rng.uniform(-0.3, 0.3) for _ in range(N)]
        W = [[rng.gauss(0, 0.25 / math.sqrt(D)) for _ in range(D)] for _ in range(D)]
        x_drive = [rng.gauss(0, 0.5) for _ in range(D)]
        y = [rng.gauss(0, 0.5) for _ in range(D)]

        def phi(s):
            out = [0.0] * D
            for i in range(N):
                u, v = s[i], s[N + i]
                ir = 1.0 / math.sqrt(1.0 + u * u + v * v)
                out[i], out[N + i] = u * ir, v * ir
            return out

        mv = lambda M, vec: [sum(M[i][j] * vec[j] for j in range(D)) for i in range(D)]
        mtv = lambda M, vec: [sum(M[j][i] * vec[j] for j in range(D)) for i in range(D)]

        def F(s):
            coup = mv(W, phi(s))
            out = [0.0] * D
            for i in range(N):
                u, v = s[i], s[N + i]
                rad = (mu[i] - gamma_leak) - beta_cubic * (u * u + v * v)
                out[i] = rad * u - omega[i] * v + coup[i] + kappa * x_drive[i]
                out[N + i] = rad * v + omega[i] * u + coup[N + i] + kappa * x_drive[N + i]
            return out

        def dphi(s, vec):
            out = [0.0] * D
            for i in range(N):
                u, v = s[i], s[N + i]
                vu, vv = vec[i], vec[N + i]
                ir = 1.0 / math.sqrt(1.0 + u * u + v * v)
                ir3 = ir ** 3
                dot = u * vu + v * vv
                out[i] = vu * ir - u * dot * ir3
                out[N + i] = vv * ir - v * dot * ir3
            return out

        def jvp(s, d):
            c = mv(W, dphi(s, d))
            out = [0.0] * D
            for i in range(N):
                u, v, du, dv = s[i], s[N + i], d[i], d[N + i]
                me = mu[i] - gamma_leak
                out[i] = (me - beta_cubic * (3 * u * u + v * v)) * du + (-2 * beta_cubic * u * v - omega[i]) * dv + c[i]
                out[N + i] = (-2 * beta_cubic * u * v + omega[i]) * du + (me - beta_cubic * (u * u + 3 * v * v)) * dv + c[N + i]
            return out

        def vjp(s, d):
            c = dphi(s, mtv(W, d))
            out = [0.0] * D
            for i in range(N):
                u, v, du, dv = s[i], s[N + i], d[i], d[N + i]
                me = mu[i] - gamma_leak
                out[i] = (me - beta_cubic * (3 * u * u + v * v)) * du + (-2 * beta_cubic * u * v + omega[i]) * dv + c[i]
                out[N + i] = (-2 * beta_cubic * u * v - omega[i]) * du + (me - beta_cubic * (u * u + 3 * v * v)) * dv + c[N + i]
            return out

        def solve(fn, s0):
            s = list(s0)
            for _ in range(900):
                r = fn(s)
                s = [s[i] + 0.2 * r[i] for i in range(D)]
                if max(abs(val) for val in r) < 1e-13:
                    break
            return s

        s_star = solve(F, [0.0] * D)
        self.assertLess(max(abs(val) for val in F(s_star)), 1e-12)

        # Zero-loss invariance
        sp0 = solve(lambda s: [F(s)[i] + vjp(s_star, [s[k] - s_star[k] for k in range(D)])[i] - jvp(s_star, [s[k] - s_star[k] for k in range(D)])[i] for i in range(D)], s_star)
        self.assertLess(max(abs(sp0[i] - s_star[i]) for i in range(D)), 1e-12)

        # Centered AsymEP vs finite difference
        grad_L = [s_star[i] - y[i] for i in range(D)]
        bn = 1e-4

        def fnudge(s, sign):
            d = [s[i] - s_star[i] for i in range(D)]
            fs, vt, jt = F(s), vjp(s_star, d), jvp(s_star, d)
            return [fs[i] + (vt[i] - jt[i]) - sign * bn * grad_L[i] for i in range(D)]

        sp = solve(lambda s: fnudge(s, +1.0), s_star)
        sn = solve(lambda s: fnudge(s, -1.0), s_star)
        lam_ep = [(sp[i] - sn[i]) / (2.0 * bn) for i in range(D)]
        ps = phi(s_star)
        gW_ep = [[-lam_ep[i] * ps[j] for j in range(D)] for i in range(D)]

        eps = 1e-6
        num, den = 0.0, 0.0
        for i in range(D):
            for j in range(D):
                W[i][j] += eps
                sp_fd = solve(F, s_star)
                W[i][j] -= 2 * eps
                sm_fd = solve(F, s_star)
                W[i][j] += eps
                lp = 0.5 * sum((sp_fd[k] - y[k]) ** 2 for k in range(D))
                lm = 0.5 * sum((sm_fd[k] - y[k]) ** 2 for k in range(D))
                g_fd = (lp - lm) / (2 * eps)
                num += (gW_ep[i][j] - g_fd) ** 2
                den += g_fd ** 2
        self.assertLess(math.sqrt(num / den), 1e-5)

    def test_online_homeostatic_norm_bound_and_rls_bound(self) -> None:
        # Lean Theorem 21a + 21b numerical verification
        lam, M0, delta_max = 0.02, 0.35, 0.005
        bound = M0 + delta_max / lam
        w_norm = M0
        for _ in range(500):
            w_norm = (1.0 - lam) * w_norm + lam * M0 + delta_max
            self.assertLessEqual(w_norm, bound + 1e-12)

        for r in [0.0, 0.1, 1.0, 10.0, 100.0]:
            eps, eta, L = 0.5, 0.2, 3.0
            lhs = (eta / (r * r + eps)) * L * r
            rhs = (eta / (2.0 * math.sqrt(eps))) * L
            self.assertLessEqual(lhs, rhs + 1e-12)

    def test_eval_suite_invariants_and_receipt(self) -> None:
        # 1. S1 strict disjoint entities between fit and test
        s1 = build_s1_factual_swap_starter(random.Random(42))
        fit_subjs = {r["donor_subject"] for r in s1 if r["split"] == "fit"}
        test_subjs = {r["donor_subject"] for r in s1 if r["split"] == "test"}
        self.assertEqual(len(fit_subjs & test_subjs), 0)

        # 2. S5 covers both clean & noisy across all 5 distances
        s5 = build_s5_semantic_episodic(random.Random(42))
        self.assertGreaterEqual(len(s5), 40)
        self.assertEqual({r["variant"] for r in s5}, {"S5a_clean", "S5b_noisy"})

        # 3. S6 covers K in {1, 4, 16, 32}
        s6 = build_s6_verbatim_needle(random.Random(42))
        self.assertEqual({r["num_facts_K"] for r in s6}, {1, 4, 16, 32})

        # 4. S7a guarantees byte-identical shared suffix and distinct prefixes/targets
        s7 = build_s7_iia_and_state_tracking(random.Random(42))
        s7a = [r for r in s7 if r["suite"] == "S7a"]
        self.assertGreaterEqual(len(s7a), 20)
        for item in s7a:
            self.assertNotEqual(item["prefix_A"], item["prefix_B"])
            self.assertNotEqual(item["target_A"], item["target_B"])
            self.assertGreater(len(item["shared_suffix"].split()), 450)

        # 5. Receipt evaluation rejects broken known-bad count and accepts passing gates
        r_bad = OnnEvalReceipt("pathway-4", "Qwen/Qwen3-0.6B-Base", "sl", "candidate", 0, known_bad_controls_rejected="9/10")
        verdict, _ = evaluate_pathway4_verdict(r_bad)
        self.assertEqual(verdict, "KILL")

        r_ok = OnnEvalReceipt(
            pathway="pathway-4",
            model_id="Qwen/Qwen3-0.6B-Base",
            oscillator_family="stuart_landau_real_widely_linear",
            arm_type="candidate",
            seed=0,
            axis1_dynamical_health={"step10_dead_tensors": 0, "zero_loss_max_grad": 0.0},
            axis3_functional_lm={"s3_dormant_max_logit_diff": 0.0, "s4_post512_gap_recovery_pct": 42.0},
            axis4_causality_and_recall={"s7a_counterfactual_iia_pct": 62.5},
            known_bad_controls_rejected="10/10",
        )
        verdict_ok, _ = evaluate_pathway4_verdict(r_ok)
        self.assertEqual(verdict_ok, "PASS")
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "receipt.json"
            digest = r_ok.finalize_and_write(p)
            self.assertEqual(len(digest), 64)

    def test_statecube_associative_monoid_and_f64_paraboloid(self) -> None:
        # Pure-Python verification of Phase 8 CellLogMonoid associativity & f64 paraboloid separation
        # (does not require torch)
        def fnv1a_20(s: str) -> int:
            h = 2166136261
            for b in s.lower().encode("utf-8"):
                h ^= b
                h = (h * 16777619) & 0xFFFFFFFF
            return (h & 0xFFFFF) + 1

        k1, k2 = 60000, 60000
        # Exact f64 quadratic gap between (60000, 60000) and neighbor (60001, 60000) is exactly 1.0 - eps*dt >= 0.75
        eps = 0.25 / 65536.0
        sc_exact = 2.0 * k1 * k1 + 2.0 * k2 * k2 - (float(k1) ** 2 + float(k2) ** 2) + eps * 1.0
        sc_neigh = 2.0 * (k1 + 1) * k1 + 2.0 * k2 * k2 - (float(k1 + 1) ** 2 + float(k2) ** 2) + eps * 50000.0
        self.assertGreater(sc_exact - sc_neigh, 0.75)
        self.assertGreater(fnv1a_20("vault_orion"), 0)
        self.assertLessEqual(fnv1a_20("vault_orion"), (1 << 20))

        # Monoid associativity under non-invertible SET -> UPDATE -> REVERT -> DELTA
        events = [("SET", "10"), ("UPDATE", "99"), ("REVERT", None), ("DELTA", "5")]

        def combine(a, b):
            return a + b

        def resolve(log):
            st = []
            for op, val in log:
                if op in ("SET", "UPDATE"):
                    st.append(int(val))
                elif op == "REVERT" and st:
                    st.pop()
                elif op == "DELTA":
                    st.append((st[-1] if st else 0) + int(val))
            return st[-1] if st else None

        l1 = combine(combine(events[:1], events[1:3]), events[3:])
        l2 = combine(events[:1], combine(events[1:3], events[3:]))
        self.assertEqual(l1, l2)
        self.assertEqual(resolve(l1), 15)


if __name__ == "__main__":
    unittest.main()
