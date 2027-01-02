"""Synthetic checks of ranking, relevance, diversity and abstention without generation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/"scripture"))
from search import Bible,load_model
from rag import retrieve,grounded,select
from local_generation import MAX_PASSAGES
bible=Bible()
model=load_model()
query="Last night a frightening dream woke me. I am scared something bad could happen."
ranked=retrieve(bible,model,query)
assert len(ranked)==20 and len(set(row[0] for row in ranked))==20
assert any("dream" in bible.rows[i][2].lower() for i,*_ in ranked[:5])
assert all(bible.rows[i][:2]!=["1TH","1:3"] for i,*_ in ranked[:3])
source=bible.context(next(i for i,r in enumerate(bible.rows) if r[:2]==["1TH","1:3"]))
assert not grounded(model,source,"Sleeping and dreaming can reflect your current state of mind.")
assert select(bible,model,"What is the capital of Italy?",lambda *args:dict(situation="",issue="",teaching=""))==[]
assert MAX_PASSAGES==3
print("20 unique candidates, held-out relevance, unrelated commentary, abstention and cap passed")

from rag import unsupported
assert unsupported("You may use symbolic meanings to guide your actions.")
assert unsupported("You can follow your dreams as a warning.")
assert not unsupported("You can talk to someone you trust about your fear.")
