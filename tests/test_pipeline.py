"""Small reproducibility and stage-to-stage tests; no PyTorch needed."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
from src.settings import load_config
from src.signal_simulation import simulate
from src.dataset import (create_manifest, load_manifest, reconstruct_capture,
                          prepare_split, load_processed, materialize_raw)
from src.preprocessing import spectrogram_and_features

class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.cfg=load_config(project_root=self.temp.name)
        self.cfg["dataset"].update(train=12, validation=8, test=8, grid_per_class=1)

    def tearDown(self):
        self.temp.cleanup()

    def test_signal_dimensions_and_determinism(self):
        for c in range(4):
            args=(2026,1,c,c,10,0,self.cfg["signal"])
            x=simulate(*args)
            self.assertEqual(x.shape,(40000,))
            np.testing.assert_array_equal(x,simulate(*args))
            im,feat=spectrogram_and_features(x,self.cfg["signal"])
            self.assertEqual(im.shape,(128,128))
            self.assertEqual(im.dtype,np.uint8)
            self.assertEqual(feat.shape,(47,))
            self.assertTrue(np.all(np.isfinite(feat)))

    def test_stage_persistence(self):
        train=create_manifest(self.cfg,"train")
        test=create_manifest(self.cfg,"test")
        self.assertNotEqual(int(train["split_id"]),int(test["split_id"]))
        np.testing.assert_array_equal(np.bincount(train["classes"]),[3,3,3,3])
        np.testing.assert_array_equal(train["classes"],load_manifest(self.cfg,"train")["classes"])
        self.assertTrue(set(train["snr_db"]).issubset(self.cfg["dataset"]["train_snr_db"]))
        prepare_split(self.cfg,"train")
        loaded=load_processed(self.cfg,"train")
        self.assertEqual(loaded["images"].shape,(12,128,128))
        self.assertEqual(loaded["features"].shape,(12,47))
        np.testing.assert_array_equal(loaded["labels"],train["labels"])
        self.assertTrue(Path(self.cfg["raw_dir"],"train_manifest.csv").is_file())

    def test_optional_raw_storage_matches_seed(self):
        m=create_manifest(self.cfg,"validation")
        p=materialize_raw(self.cfg,"validation",m)
        raw=np.load(p,mmap_mode="r")
        np.testing.assert_array_equal(raw[0],reconstruct_capture(self.cfg,m,0))
        prepare_split(self.cfg,"validation")
        data=load_processed(self.cfg,"validation")
        im,_=spectrogram_and_features(raw[0],self.cfg["signal"])
        np.testing.assert_array_equal(im,data["images"][0])
        del raw

if __name__=="__main__":
    unittest.main()
