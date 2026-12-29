"""Synthetic UAT-N01 regression cases, without private conversations."""
from pathlib import Path
import sys
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).parent/"scripture"))
from search import Bible,load_model
from perspectives import conflict_context
from quality import restatement
from rag import validated_meaning,dispute,complementary
bible=Bible()
model=load_model()
q="My manager blamed me for a mistake I didn't make."
assert conflict_context(q,model)=="dispute"
assert conflict_context("We stopped speaking after a disagreement.",model)=="dispute"
assert conflict_context("I want to make amends for hurting someone.",model) is None
assert conflict_context("I am grateful for my friends.",model) is None
i=next(i for i,r in enumerate(bible.rows) if r[:2]==["PRO","25:9"])
src=bible.context(i)
copy="Debate your case with your neighbor to avoid betraying someone's trust."
assert restatement(copy,src["target"])
lesson="The lesson is to handle disputes with care and respect, avoiding actions that could harm others."
profile=dict(others="",longing="")
assert validated_meaning(copy+" "+lesson,model,src,profile,q)==lesson
with patch("rag.grounded",return_value=True):
    extra="Keeping private information safe allows others to speak honestly."
    assert validated_meaning(lesson+" "+extra,model,src,profile,q)==lesson+" "+extra
with patch("rag.retrieve",return_value=[]) as calls:
    dispute(bible,model,q,lambda *args:dict(actions=["exclusion","insult"],virtues=["kindness","patience"]))
    queries=[c.args[2] for c in calls.call_args_list]
    for term in ("exclusion","insult","kindness","patience"):
        assert sum(term in query for query in queries)==1
i=next(i for i,row in enumerate(bible.rows) if row[2].endswith(".") and len(row[2].split())>8)
candidates=[(i,4,.5,.3,.6)]
assert complementary(bible,[candidates]*4)==[i]
print("Dispute routing, independent searches, diversity and explanation checks passed")

