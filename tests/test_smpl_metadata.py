import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from skel.alignment.utils import load_smpl_seq


class SmplMetadataTest(unittest.TestCase):
    def test_gender_falls_back_only_when_absent(self):
        data = dict(poses=np.zeros((2, 72)), betas=np.zeros(10), trans=np.zeros((2, 3)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sequence.pkl"
            with path.open("wb") as f:
                pickle.dump(data, f)
            self.assertEqual(load_smpl_seq(str(path), gender="female")["gender"], "female")

            data["gender"] = "male"
            with path.open("wb") as f:
                pickle.dump(data, f)
            self.assertEqual(load_smpl_seq(str(path))["gender"], "male")
            self.assertEqual(load_smpl_seq(str(path), gender="female")["gender"], "male")

            npz = path.with_suffix(".npz")
            np.savez(npz, **data)
            self.assertEqual(load_smpl_seq(str(npz), gender="female")["gender"], "male")
