"""Small offline regression tests for the main leakage and fusion failure modes."""

import unittest
import json
from compare import mix, screen, weight
from gate_models import fit_models, predict_models

import numpy as np

from dataset import groups, clean
from fusion import fuse, measures, partitions


class Checks(unittest.TestCase):
    def test_transitive(self):
        keys = [('t', 'i'), ('t', 'j'), ('u', 'j'), ('a', 'x'), ('', 'b'), ('', 'c')]
        self.assertEqual(groups(keys).tolist(), [0, 0, 0, 3, 4, 5])

    def test_preserve_wording(self):
        self.assertEqual(clean('RT @a: @b NOT bad! #Wow  https://a.bc'), '@user NOT bad! #Wow http')

    def test_split(self):
        g = np.arange(360) // 3
        y = np.arange(360) % 3
        covered = []
        for a, b in partitions(y, g, np.arange(len(y)), 4, 43):
            self.assertFalse(set(g[a]) & set(g[b]))
            covered.extend(b.tolist())
        self.assertEqual(sorted(covered), list(range(360)))

    def test_entropy_limits(self):
        t = np.array([[1 / 3] * 3, [1.0, 0.0, 0.0]])
        v = np.array([[0.0, 0.0, 1.0]] * 2)
        p = fuse(t, v, np.full(3, 1 / 3), alpha=0.6, gate='entropy')
        np.testing.assert_allclose(p[0], 0.4 * t[0] + 0.6 * v[0])
        np.testing.assert_allclose(p[1], t[1])

    def test_missing(self):
        prior = np.array([0.3, 0.1, 0.6])
        t = np.array([[0.3, 0.35, 0.35]])
        for left, right in [(t, None), (None, t)]:
            p = fuse(left, right, prior, alpha=0.6, beta=0.45, gate='entropy', gamma=0.5)
            raw = t / prior**0.45
            np.testing.assert_allclose(p, raw / raw.sum())
        with self.assertRaises(ValueError):
            fuse(None, None, prior)

    def test_macro_f1(self):
        r = measures(np.arange(3), np.array([0, 1, 1]))
        self.assertAlmostEqual(r['macro_f1'], (1 + 2 / 3) / 3)
        self.assertAlmostEqual(r['accuracy'], 2 / 3)

    def test_dual_confidence(self):
        t = np.array([[1 / 3] * 3, [0.8, 0.1, 0.1], [0.9, 0.05, 0.05]])
        v = np.array([[0.8, 0.1, 0.1], [1 / 3] * 3, [0.9, 0.05, 0.05]])
        cfg = dict(gate='dual', alpha=0.5, beta=0.45)
        w = weight(t, v, cfg)
        self.assertGreater(w[0], 0.999)
        self.assertLess(w[1], 0.001)
        self.assertAlmostEqual(w[2], 0.5)
        np.testing.assert_allclose(w + weight(v, t, cfg), 1)

    def test_masked_adjustment(self):
        t = np.array([[0.2, 0.3, 0.5]])
        prior = np.array([0.25, 0.15, 0.6])
        cfg = {'gate': 'offset', 'alpha': 0.6, 'beta': 0.0, 'mult': [1.2, 2.0, 1.0]}
        for a, b in [(t, None), (None, t)]:
            np.testing.assert_allclose(mix(a, b, prior, cfg), np.array([[0.24, 0.6, 0.5]]) / 1.34)
        with self.assertRaises(ValueError):
            mix(None, None, prior, cfg)

    def test_original_formula(self):
        rng = np.random.default_rng(43)
        t, v = rng.dirichlet(np.ones(3), (2, 100))
        prior = np.array([0.25, 0.15, 0.6])
        for gate in ['entropy', 'fixed']:
            cfg = dict(gate=gate, alpha=0.6, beta=0.45)
            np.testing.assert_allclose(mix(t, v, prior, cfg), fuse(t, v, prior, **cfg))

    def test_screen_before_ranking(self):
        baseline = {'score': 0.70, 'accuracy': 0.76}
        rejected = {'score': 0.72, 'accuracy': 0.75}
        accepted = {'score': 0.71, 'accuracy': 0.76}
        self.assertIs(screen([rejected], baseline), baseline)
        self.assertIs(screen([rejected, accepted], baseline), accepted)

    def test_estimators_roundtrip(self):
        rng = np.random.default_rng(42)
        t, v = rng.dirichlet(np.ones(3), (2, 180))
        y = np.arange(180) % 3
        prior = np.bincount(y) / len(y)
        p = fit_models(t, v, y)
        before = predict_models(p, t, v, prior)
        after = predict_models(json.loads(json.dumps(p)), t, v, prior)
        for key in ['mlp', 'plain', 'balanced', 'cascade']:
            np.testing.assert_array_equal(before[key], after[key])
            np.testing.assert_allclose(before[key].sum(axis=1), 1)
            self.assertTrue((before[key] >= 0).all())

    def test_canonical_columns(self):
        from fusion import HEADS
        from compare import compare, select

        rng = np.random.default_rng(23)
        heads = {h: rng.dirichlet(np.ones(3), 120) for h in HEADS}
        # Use the production selector, so all four gate families are present.
        info, _, _ = select(heads, np.arange(120)%3)
        a = compare(heads, info)[0]
        b = compare(dict(reversed(list(heads.items()))), info)[0]
        from verify import METHODS, K_METHODS, REFERENCE
        from confirm import CONTROLS
        self.assertEqual(list(a), list(b))
        self.assertEqual(list(a), METHODS)
        self.assertEqual(list(CONTROLS), K_METHODS)
        self.assertTrue(set(REFERENCE).issubset(a))
        self.assertFalse(set(REFERENCE).intersection(K_METHODS))
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])

    def test_repeat_decision(self):
        from stability import decision

        def metric(a, m, n):
            return dict(accuracy=a, macro_f1=m, f1=[0, n, 0], score=0.6 * a + 0.4 * m)

        src = {
            str(i): dict(fusion=metric(0.75, 0.63, 0.38), plain=metric(0.76, 0.64, 0.39))
            for i in (137, 2027)
        }
        src['42'] = dict(fusion=metric(0.9, 0.9, 0.9), plain=metric(0.1, 0.1, 0.1))
        self.assertEqual(decision(src)['deployed'], 'plain')
        for bad in [metric(0.749, 0.8, 0.4), metric(0.9, 0.629, 0.4), metric(0.8, 0.7, 0.35)]:
            src['137']['plain'] = bad
            self.assertEqual(decision(src)['deployed'], 'fusion')
        for i in ('137', '2027'):
            src[i]['plain'] = metric(0.752, 0.632, 0.38)
        self.assertEqual(decision(src)['deployed'], 'fusion')

    def test_missing_stack(self):
        from compare import stack

        rng = np.random.default_rng(107)
        a, b = rng.dirichlet(np.ones(3), (2, 210))
        meta = fit_models(a, b, np.arange(210) % 3)
        prior = np.array([0.33, 0.33, 0.34])
        np.testing.assert_allclose(
            stack(meta, None, b, prior), stack(meta, np.tile(a.mean(0), (len(b), 1)), b, prior)
        )
        np.testing.assert_allclose(
            stack(meta, a, None, prior), stack(meta, a, np.tile(b.mean(0), (len(a), 1)), prior)
        )
        with self.assertRaises(ValueError):
            stack(meta, None, None, prior)


class KernelChecks(unittest.TestCase):
    def setUp(self):
        from kernels import Settings, partition

        rng = np.random.default_rng(112)
        self.cfg = Settings()
        self.tr = np.arange(18)
        self.va = np.arange(18, 25)
        self.y = np.array([0] * 4 + [1] * 6 + [2] * 8)
        self.views = dict(a=rng.normal(size=(25, 7)), b=rng.normal(size=(25, 9)))
        self.train, self.valid = partition(self.views, self.tr, self.va, ['a'], ['b'])

    def test_exact_solution(self):
        from kernels import fit

        t, v = self.train
        tt, vv = self.valid
        cfg = self.cfg
        wt, wv = 1 - cfg.image_weight, cfg.image_weight
        # Independent formulation as a product of two radial kernels.
        kernel = lambda x, z: np.exp(wt * cfg.gamma * (x - 1)) * np.exp(wv * cfg.gamma * (z - 1))
        y = np.eye(3)[self.y]
        prior = y.mean(0)
        dual = np.linalg.solve(kernel(t, v) + cfg.ridge * np.eye(len(y)), y - prior)
        ref = (prior + kernel(tt, vv) @ dual) / prior**cfg.beta
        fitted = fit(cfg, self.y, t, v)
        np.testing.assert_allclose(fitted.scores(tt, vv), ref, atol=1e-12)
        np.testing.assert_allclose(fitted.raw(tt, vv).sum(1), 1, atol=1e-12)
        perm = np.random.default_rng(14).permutation(len(y))
        alt = fit(cfg, self.y[perm], t[perm][:, perm], v[perm][:, perm])
        np.testing.assert_allclose(alt.scores(tt[:, perm], vv[:, perm]), ref, atol=1e-12)

    def test_excluded_query(self):
        from kernels import partition, fit

        orig = fit(self.cfg, self.y, *self.train)
        self.views['a'][-1] *= -400.0
        self.views['b'][-1] += 100.0
        train, valid = partition(self.views, self.tr, self.va, ['a'], ['b'])
        changed = fit(self.cfg, self.y, *train)
        np.testing.assert_array_equal(changed.dual, orig.dual)
        np.testing.assert_allclose(changed.raw(*valid)[:-1], orig.raw(*self.valid)[:-1])
        with self.assertRaises(ValueError):
            partition(self.views, self.tr, np.array([7, 19]), ['a'], ['b'])
        with self.assertRaises(ValueError):
            fit(self.cfg, self.y, *self.valid)

    def test_same_coefficients_when_masked(self):
        from kernels import fit

        model = fit(self.cfg, self.y, *self.train)
        dual = model.dual.copy()
        for t, v in ((self.valid[0], None), (None, self.valid[1])):
            kept = v if t is None else t
            ref = model.prior + np.exp(self.cfg.gamma * (kept - 1)) @ dual
            np.testing.assert_allclose(model.raw(t, v), ref)
        np.testing.assert_array_equal(dual, model.dual)
        with self.assertRaises(ValueError):
            model.predict()

    def test_frozen_partition_identity(self):
        import tempfile
        from pathlib import Path
        from visual_groups import verify_partition

        groups = np.arange(4)
        data = dict(y=np.array([0, 1, 0, 1]), groups=groups, ids=['11', '22', '33', '44'])
        splits = [('0', [2, 3], [0, 1], [-1, -1, 1, 0]), ('1', [0, 1], [2, 3], [1, 0, -1, -1])]
        head = 'guid,group,outer,inner_0,inner_1\n'
        rows = '11,0,0,-1,1\n22,1,0,-1,0\n33,2,1,1,-1\n44,3,1,0,-1\n'
        with tempfile.TemporaryDirectory() as place:
            file = Path(place) / 'split.csv'
            file.write_text(head + rows)
            verify_partition(file, data, splits)
            for changed in ['99,0,0,-1,1', '11,2,0,-1,1', '11,0,1,-1,1', '11,0,0,-1,0']:
                file.write_text(head + rows.replace('11,0,0,-1,1', changed))
                with self.assertRaises(ValueError):
                    verify_partition(file, data, splits)

    def test_confirmation_gate(self):
        from confirm import SEEDS, decide

        def row(a, b, c):
            return dict(accuracy=a, macro_f1=b, f1=[0, c, 0], score=0.6 * a + 0.4 * b)

        trials = {
            str(seed): dict(metrics=dict(product=row(0.75, 0.61, 0.36), fusion=row(0.73, 0.60, 0.35)))
            for seed in SEEDS
        }
        self.assertEqual(decide(trials)['deployed'], 'product')
        for trial in trials.values():
            trial['metrics']['product'] = row(0.77, 0.61, 0.34)
        self.assertEqual(decide(trials)['deployed'], 'fusion')
        for trial in trials.values():
            trial['metrics']['product'] = row(0.731, 0.601, 0.38)
        self.assertEqual(decide(trials)['deployed'], 'fusion')
        for trial in trials.values():
            trial['metrics']['product'] = row(0.76, 0.61, 0.38)
        trials[str(SEEDS[-1])]['metrics']['product'] = row(0.729, 0.62, 0.4)
        self.assertEqual(decide(trials)['deployed'], 'fusion')

    def test_confirmation_replay(self):
        from confirm import fit_fold, CONTROLS, SHUFFLES, TEXT, IMAGE
        from verify_full import check_kernel
        from verify import RAW_COLS, T_VIEW, V_VIEW, LOCKED
        from confirm import CONFIG
        from dataclasses import asdict
        from dataset import LABELS

        rng = np.random.default_rng(121)
        names = sorted(set(TEXT + IMAGE + ('crop', 'full', 'center', 'uncropped')))
        arrays = {k: rng.normal(size=(25, 8)) for k in names}
        self.assertEqual([list(TEXT), list(IMAGE), asdict(CONFIG)], [T_VIEW, V_VIEW, LOCKED])
        y = np.r_[self.y, np.zeros(len(self.va), dtype=int)]
        labels, raw, null, single = fit_fold(arrays, self.tr, self.va, y, 123, 0)
        self.assertEqual(list(labels), list(CONTROLS))
        self.assertEqual(null.shape, (SHUFFLES, len(self.va)))
        np.testing.assert_array_equal(single[:, :3].argmax(1), labels["keep_text"])
        np.testing.assert_array_equal(single[:, 3:].argmax(1), labels["keep_image"])
        expected = [
            {**dict(zip(RAW_COLS, raw[i])), **{k: LABELS[p[i]] for k, p in labels.items()}}
            for i in range(len(self.va))
        ]
        check_kernel(arrays, y, self.tr, self.va, expected, True)
        # Changing an absent input should not alter the corresponding masked result.
        for group, keep in [(IMAGE, 'keep_text'), (TEXT, 'keep_image')]:
            changed = {k: v.copy() for k, v in arrays.items()}
            for k in group:
                changed[k][self.va] *= -10
            alt, _, _, _ = fit_fold(changed, self.tr, self.va, y, 123, 0)
            np.testing.assert_array_equal(labels[keep], alt[keep])

    def test_stratified_pairing_control(self):
        from pairing import fold_permutations, merge_folds, summarize, REPEATS, joint_errors

        rows = [dict(fold=1, truth='a', keep_text=t, keep_image=v, product=p)
                for t, v, p in [('a', 'a', 'a'), ('b', 'b', 'a')]]
        self.assertEqual(joint_errors(rows), {'both_wrong': 1, 'still_wrong': 0, 'expected': 0.5})
        rows[0]['fold'] = 0
        self.assertEqual(joint_errors(rows)['expected'], 1.0)

        # Each image votes for its true class, each text contributes equally.
        y = np.array([0, 2, 1, 0, 1, 2])
        prior, left = np.full(3, 1 / 3), np.ones((len(y), 3))
        right, dual = np.eye(3)[y], np.eye(3)
        args = (123, 4, y, left, right, dual, prior, 0.25)
        unrestricted, matched, unmoved = fold_permutations(*args, right + prior, y)
        np.testing.assert_array_equal(matched, np.tile(y, (REPEATS, 1)))
        self.assertTrue(np.any(unrestricted != matched))
        self.assertTrue(np.any(unmoved < len(y)))
        expected = []
        for pred in unrestricted:
            m = measures(y, pred)
            expected.append([m['accuracy'], m['macro_f1'], m['f1'][1], m['score']])
        block = (np.arange(len(y)), (unrestricted, matched, unmoved))
        rows = merge_folds(y, [block], expected)
        self.assertEqual(summarize({'123': rows}, [123], [2, 2, 2])['mean'], [1, 1, 1])
        with self.assertRaises(AssertionError):
            merge_folds(y, [block, block], expected)
        with self.assertRaises(AssertionError):
            fold_permutations(*args, right + prior + 0.01, y)
        rows[0][0] += 1
        with self.assertRaises(AssertionError):
            summarize({'123': rows}, [123], [2, 2, 2])

    def test_visual_groups(self):
        from visual_groups import join, extra_edges

        # Include exact-text links, two boundary distances and a wrong aspect ratio.
        images = np.arange(0, 10, 2, dtype=np.uint8)[:, None, None, None] * np.ones(
            (5, 16, 16, 3), np.uint8
        )
        groups = np.array([0, 1, 2, 0, 4])
        edges = extra_edges(images, [(100, 100), (102, 100), (101, 100), (100, 100), (110, 100)], groups)
        self.assertEqual([(i, j) for i, j, _ in edges], [(0, 1), (1, 2), (2, 3)])
        self.assertEqual(join(groups, edges).tolist(), [0, 0, 0, 0, 4])


if __name__ == '__main__':
    unittest.main()
