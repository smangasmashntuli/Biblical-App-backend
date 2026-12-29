"""Synthetic regression cases for family conflict and role reversal."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/"scripture"))
from perspectives import personal_conflict,perspectives
from search import Bible,load_model,quick_search

model=load_model()
bible=Bible()
message="My father keeps insulting us children. His rejection leaves me angry and hurt. Does God care?"
assert personal_conflict(message,model)
assert quick_search(message,model)["kind"]=="busy"
for text in ("I miss my father who died last winter.", "I want to make amends for hurting someone.", "I am grateful for my friends."):
    assert not personal_conflict(text,model),text
def profile(*args):
    return dict(roles=["father"],harm="insults",emotion="anger",virtues=["patience","forgiveness"])
hits=perspectives(bible,model,message,profile)
assert 2<=len(hits)<=3 and len(set(hits))==len(hits)
texts=[bible.rows[i][2].lower() for i in hits]
assert any("father" in t and "children" in t for t in texts)
assert any("honor" in t for t in texts)
assert all(bible.passage(i)["reference"]!="Micah 3:2" for i in hits)
print("Family conflict checks passed")
