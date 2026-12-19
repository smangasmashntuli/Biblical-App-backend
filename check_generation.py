import sys
from pathlib import Path
from unittest.mock import patch
import json
sys.path.insert(0,str(Path(__file__).parent/"scripture"))
from local_generation import explain
from search import Bible
bible=Bible()
for i in [0,len(bible.rows)//2,-1]:
    passage=bible.passage(i)
    note=dict(meaning="A generated explanation of the supplied passage.", application="A generated reflection on your situation.")
    with patch("local_generation.commentary",return_value=json.dumps(note)) as llm:
        assert explain(passage,"user message")==dict(passage,commentary=note)
        assert llm.call_args.args==(passage["text"],"user message")
    for invalid in ["broken", "{}", json.dumps(dict(note,reference="fake")),json.dumps(dict(note,application="You will get a job."))]:
        with patch("local_generation.commentary",return_value=invalid):
            assert explain(passage,"message")==passage
    with patch("local_generation.commentary",side_effect=TimeoutError):
        assert explain(passage,"message")==passage
print("Commentary input, output and fallback checks passed")

