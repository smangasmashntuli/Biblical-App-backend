"""Offline regression checks. Synthetic cases only, no history or saved reader data."""
import sys
import numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/"scripture"))
from search import Bible, guidance, chapter_chat
from quality import review
from local_generation import choose
from unittest.mock import patch

bible=Bible()
chapter_one=bible.chapter_ids["GEN","1"]
assert chapter_one and [bible.rows[i][1] for i in chapter_one]==[
    f"1:{number}" for number,_ in bible.chapters["GEN","1"]
]
profile=dict(themes=["comparison"],principles=["gratitude"],speaker="I feel behind",others="A friend has a house",longing="a home",issue="comparison")
source=bible.context(0)
message="My friend has a house and I have nothing."
good=dict(meaning="The underlying principle encourages careful reflection on our attitudes.",application="You could ask what matters most to you today.")
assert not review(good,source,profile,message,[])
for bad in [dict(good,application="You should appreciate your current house and belongings."),dict(good,meaning=source["target"]),dict(good,application="You should appreciate your house and belongings."),dict(good,application="You will get a new house."),dict(good,reference="fake")]:
    assert review(bad,source,profile,message,[])
assert review(good,source,profile,message,[dict(commentary=good)])
assert choose(lambda *args:dict(ids=[0,1,1,2,7,3,4,5]),message,profile,[{}]*5)==[1,2,3]
with patch.object(bible,"shortlist",return_value=[1,2,3,4,5]),patch("search.interpret",return_value=profile),patch("search.choose",return_value=[1]):
    with patch("search.draft",side_effect=[dict(good,meaning=bible.rows[1][2]),good]) as llm:
        output=guidance(bible,None,message,None)
        assert output["passages"][0]["commentary"]==good and llm.call_count==2
        assert llm.call_args.args[3]["before"] and llm.call_args.args[3]["after"]
    with patch("search.draft",side_effect=TimeoutError):
        output=guidance(bible,None,message,None)
        assert output["passages"]==[bible.passage(1)]
assert not review(dict(good,application="I can imagine how hard this feels for you. Take a quiet moment."),source,profile,message,[])
assert review(dict(good,application="I lost my confidence when you got ahead of me."),source,profile,message,[])
with patch.object(bible,"shortlist",return_value=[1]),patch("search.interpret",return_value=profile),patch("search.choose",return_value=[1]):
    with patch("search.draft",side_effect=[dict(good,application="Try to enjoy your house today."),good]) as llm:
        output=guidance(bible,None,message,None)
        assert llm.call_args.args[3]["validated_meaning"]==good["meaning"]
        assert output["passages"][0]["commentary"]==good

from contextlib import contextmanager
from types import SimpleNamespace
chapter_data = SimpleNamespace(
    books={"GEN":"Genesis"},
    chapter_ids={("GEN","1"):[0,1]},
    vectors=np.array([[1.,0.],[0.,1.]]),
    rows=[("GEN","1:1","In the beginning."),("GEN","1:2","The earth was formless.")],
)
class QueryModel:
    def encode(self, *_args, **_kwargs):
        return np.array([[1.,0.]])
def chapter_ask(_task, data, _schema, _limit):
    assert data["question"] == "What does verse one say?"
    assert data["conversation"] == [{"role":"user","content":"I feel unsure."}]
    return {"answerable":True,"answer":"The chapter begins with creation.","verses":[1,99]}
@contextmanager
def fake_session():
    yield chapter_ask
with patch("search.open_bible",return_value=chapter_data),patch("search.session",fake_session),patch("safety_screen.urgent",return_value=False):
    output=chapter_chat(
        {"message":"What does verse one say?","chapter":{"code":"GEN","number":1},
         "history":[{"role":"user","content":"I feel unsure."}]},
        QueryModel(),
    )
    assert output["kind"]=="chapter_answer"
    assert output["passages"]==[{
        "reference":"Genesis 1:1","text":"In the beginning.",
        "translation":"World English Bible (WEB)",
    }]
print("Passed quote, ownership, duplication, citation, cap, context, retry and fallback checks")


