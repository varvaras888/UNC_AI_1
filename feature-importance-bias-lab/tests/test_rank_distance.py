import unittest
import pandas as pd
from src.rank_distance import ROOT, calculate, compare


class RankDistanceTests(unittest.TestCase):
    def test_paired_rows_and_export(self):
        pairs, summary = calculate()
        self.assertEqual(len(summary), 24)
        self.assertTrue((pairs.groupby(["unit", "contrast", "method"]).size() == 5).all())
        for table, file in [(pairs, "rank_pairs"), (summary, "rank_distance")]:
            pd.testing.assert_frame_equal(table, pd.read_csv(ROOT/"research"/(file+".csv")),
                                          rtol=0, atol=1e-8)

    def test_feature_alignment_and_ties(self):
        rows = []
        for name in "E00 N01 N02 N03 E03 E06 E09".split():
            for i in range(1,14):
                r = 1.5 if i <= 2 and name == "N03" else i
                rows.append([42,name,"age" if i==1 else str(i),r,r,r])
        df = pd.DataFrame(rows, columns="model_seed experiment_id feature mdi_original_rank pi_original_rank mdi_oob_original_rank".split())
        result = compare(df.sample(frac=1, random_state=5), "model_seed")
        k = result[result.contrast == "K"]
        self.assertAlmostEqual(k.distance.mean(), 1/13)
        self.assertEqual(k.age_delta.mean(), .5)
        with self.assertRaises((ValueError, KeyError)):
            compare(df.iloc[:-1], "model_seed")
