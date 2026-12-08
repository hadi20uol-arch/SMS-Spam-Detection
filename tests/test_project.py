"""Smoke tests for preprocessing, real dataset, predictions and validation."""
import sys, unittest, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from spam_core import ROOT, normalize_text, preprocess, load_model, predict_messages
from train import read_dataset
from app import parse_csv

class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.model=load_model()
    def test_normalization(self): self.assertEqual(normalize_text('  HELLO\tWorld '),'hello world')
    def test_tokens(self): self.assertEqual(preprocess('Visit https://abc.test 12345').split(),['visit','urltoken','numbertoken'])
    def test_dataset(self):
        data,stats=read_dataset(ROOT/'data'/'spam.csv'); self.assertEqual(stats['raw_rows'],5572); self.assertFalse(data.key.duplicated().any()); self.assertEqual(set(data.label),{'ham','spam'})
    def test_predictions(self):
        results=predict_messages(self.model,['Congratulations! Claim your free cash prize now. Call 08001234567.','Are you coming to university tomorrow? Meet me at the library.']); self.assertEqual([p['label'] for p in results],['spam','ham'])
    def test_empty(self):
        for bad in [[],[' '],[None],['a'*10001],['hi']*501]:
            with self.subTest(bad=str(type(bad))):
                with self.assertRaises(ValueError): predict_messages(self.model,bad)
    def test_csv(self): self.assertEqual(parse_csv('message\n"Hello, friend"\n'),['Hello, friend'])
    def test_bad_csv(self):
        with self.assertRaises(ValueError): parse_csv('wrong\nhello\n')
    def test_www_url(self):
        self.assertEqual(preprocess('Go to www.prize.com now').split(),['go','to','urltoken','now'])
    def test_metrics(self):
        d=json.loads((ROOT/'results'/'metrics.json').read_text()); chosen=d['selected_model']; self.assertEqual(chosen,max(d['models'],key=lambda n:d['models'][n]['cv_f1'])); self.assertEqual(sum(sum(r) for r in d['models'][chosen]['confusion_matrix']),d['split']['test_rows'])
if __name__=='__main__': unittest.main()
