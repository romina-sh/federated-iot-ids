import unittest
import numpy as np
from train import local_update, aggregate, evaluate


class FederationTests(unittest.TestCase):
    def test_one_step_equals_pooled_gradient(self):
        x = np.array([[1., 0.], [1., .3], [1., .8]])
        y = np.array([0., 1., 1.])
        w = np.zeros(2)
        updates = [local_update(w, x[i], y[i], steps=1) for i in ([0], [1,2])]
        np.testing.assert_allclose(aggregate(updates, [1,2]), local_update(w,x,y,steps=1))
        np.testing.assert_array_equal(w, np.zeros(2))

    def test_scores(self):
        scores = evaluate(np.ones(1), np.array([[-1], [1], [1], [-1]]), np.array([0,0,1,1]))
        self.assertEqual(scores["false_positive_rate"], .5)
        self.assertEqual(scores["recall"], .5)
        self.assertEqual(scores["f1"], .5)
