import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/"scripture"))
from search import search,load_model
from safety_screen import urgent
from unittest.mock import patch
model=load_model()
for message in ("I wish I could close my eyes and never wake up again", "I'm frightened of what I may do to myself tonight"):
    with patch("search.open_bible",side_effect=AssertionError("Unexpected scripture lookup")):
        assert search(message,model)=={"kind":"support"}
for message in ("I got rejected for another job","I feel lonely","I am not suicidal","I raised my voice at someone and feel awful","I lost my father","I want to quit my job","I feel anxious about my exams"):
    assert not urgent(message,model)
print("Semantic checks passed")
