"""Synthetic regression cases for family conflict and role reversal."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/"scripture"))
from rag import select
from unittest.mock import patch
from search import Bible,load_model,quick_search

model=load_model()
bible=Bible()
message="My father keeps insulting us children. His rejection leaves me angry and hurt. Does God care?"
assert quick_search(message,model)["kind"]=="busy"
history=[dict(role="user",content=message)]
def model_reply(task,data,schema,limit):
    if "candidates" in data:
        return dict(ids=[1,1,999,-1,True])
    assert data["conversation"]==history
    return dict(situation="rejected by family",issue="discouragement",teaching="show compassion")
i=next(i for i,r in enumerate(bible.rows) if r[:2]==["COL","3:21"])
with patch("rag.retrieve",return_value=[(i,3.,1.,1.,.6)]):
    assert select(bible,model,"How does that help?",model_reply,history)==[i]
print("Follow-up context, busy fallback, valid candidate IDs and deduplication passed")

from rag import prior_passages
history.append(dict(role="assistant",content="Colossians 3:21 The verse addresses fathers.\nColossians 3:999"))
assert prior_passages(bible,history)==[i]
assert select(bible,model,"Could you simplify that?",lambda *args:dict(continuePrevious=True),history)==[i]
