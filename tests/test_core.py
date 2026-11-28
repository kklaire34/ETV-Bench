import unittest, json
from pathlib import Path
from evaluation.evaluate import score_error_detection,score_reading,identity_map,normalize_number,parse_task_response
from evaluation.nls import normalized_label_shift

class CoreTests(unittest.TestCase):
 def test_sample_ground_truth_and_state(self):
  g=json.loads(next(Path("samples").glob("*.json")).read_text(encoding="utf-8"));self.assertEqual(g["state"],"S0");self.assertTrue(all(x["E"]==x["T"]==x["V"] for x in g["values"]))
 def test_detection(self):
  x={"member_id":"A","series_id":"s","error_type":"INCORRECT_ENCODING"};m=score_error_detection([x],[x])["by_error_type"]["INCORRECT_ENCODING"];self.assertEqual((m["TP"],m["FP"],m["FN"],m["f1"]),(1,0,0,1))
 def test_duplicate(self):
  x={"member_id":"A","series_id":"s","error_type":"INCORRECT_ENCODING"};self.assertEqual(score_error_detection([x],[x,x])["duplicate_predictions_removed"],1)
 def test_missing(self):
  t=[{"member_id":"A","series_id":"s","V":10,"unit":"value"}];self.assertEqual(score_reading(t,[],"V",200)["returned_valid"],0)
 def test_identity(self):
  gt=[{"member_id":"A","member_name":"A","series_id":"s","series_name":"S"}];m,i=identity_map([{"member_name":"a","series_name":"s","value":1}],gt);self.assertEqual(m[0]["member_id"],"A");self.assertFalse(i)
 def test_units(self):self.assertEqual(normalize_number("50%"),50);self.assertEqual(normalize_number(.5,"proportion"),50)
 def test_nls(self):self.assertEqual(normalized_label_shift(10,10,5),1);self.assertIsNone(normalized_label_shift(5,5,5))
 def test_invalid(self):self.assertNotEqual(parse_task_response("autonomous_review","not json")[1],"clean_valid")
 def test_truncated(self):self.assertNotEqual(parse_task_response("autonomous_review",{"errors":[],"uncertain_items":[]},"length")[1],"clean_valid")
if __name__=="__main__":unittest.main()
