"""Offline regression checks. Synthetic cases only, no history or saved reader data."""
import sys
import numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/"scripture"))
from search import Bible, guidance, chapter_chat
from quality import review
import rag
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
assert not review(dict(good,application="I can imagine how hard this feels for you. Take a quiet moment."),source,profile,message,[])
assert review(dict(good,application="I lost my confidence when you got ahead of me."),source,profile,message,[])

# Never expose reader input to the meaning stage. Validate citations from the archive.
calls=[]
def draft(task,data,*args):
    calls.append(data)
    if "verse" in data:
        assert message not in str(data)
        assert "context" in data
        return good["meaning"]
    assert data["situation"]==message
    return good["application"]

with patch("perspectives.personal_conflict",return_value=False), patch("rag.grounded",return_value=True):
    result=rag.explain(bible,None,message,[1,2,3,4],draft)
    assert result["kind"]=="verse" and len(result["passages"])==1
    assert len(calls)==6 and result["passages"][0]["reference"]==bible.passage(1)["reference"]
    for unsafe in ("You can be sure this will happen.", "You can enjoy your house today.",good["meaning"]):
        def unsafe_draft(task,data,*args):
            return good["meaning"] if "verse" in data else unsafe
        assert rag.explain(bible,None,message,[1],unsafe_draft)=={"kind":"clarify"}
with patch("rag.select",return_value=[]):
    assert guidance(bible,None,message,None)=={"kind":"clarify"}
with patch("perspectives.personal_conflict",return_value=False), patch("rag.grounded",return_value=False):
    assert rag.explain(bible,None,message,[1],draft)=={"kind":"clarify"}
def timeout(*args):
    raise TimeoutError()
with patch("perspectives.personal_conflict",return_value=False):
    assert rag.explain(bible,None,message,[1],timeout)=={"kind":"clarify"}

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
print("Passed quote, ownership, duplication, citation, cap, context, isolation and abstention checks")



