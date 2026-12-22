import unittest
import numpy as np
from audit import cosine, compare_senses, center_on_controls, read_csv, ROOT
from probe_live import target_token_indices


class ProbeTests(unittest.TestCase):
    def test_cosine(self):
        self.assertAlmostEqual(cosine([1,2],[2,4]),1)
        self.assertEqual(cosine([1,0],[0,1]),0)
        with self.assertRaises(ValueError):cosine([0,0],[1,1])

    def test_offsets(self):
        self.assertEqual(target_token_indices("The banking system","banking",[(0,0),(0,3),(4,8),(8,11),(12,18),(0,0)]),[2,3])
        with self.assertRaises(ValueError):target_token_indices("The banking system","bank",[(0,3)])

    def test_recorded_matrix(self):
        rows=read_csv(ROOT/"records"/"bank_similarity.csv")
        matrix=[[float(r[str(i)]) for i in range(1,7)] for r in rows]
        result=compare_senses(matrix)
        self.assertAlmostEqual(result["minimum_across_sense"],.608)
        self.assertGreater(result["mean_within_sense"],result["mean_across_sense"])

    def test_control_boundaries(self):
        rows=read_csv(ROOT/"records"/"object_controls.csv")
        centered,*_=center_on_controls(rows)
        self.assertTrue(all(r["recomputed_verdict"]=="inside the range" for r in centered if r["group"]=="control"))


if __name__=="__main__":unittest.main()
