"""Local regression checks. Synthetic questions only, no saved chat data."""
import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).parent/"scripture"))
import search

model=search.load_model()
def chapter(message):
    return search.chapter_chat(dict(chapter=dict(code="ROM",number=2),message=message),model)

with patch("search.guidance",side_effect=AssertionError("Left chapter")), patch("search.session") as session:
    ask=session.return_value.__enter__.return_value
    ask.return_value=dict(answerable=False,answer="",verses=[])
    assert chapter("What is the weather?")["kind"]=="none"
    ask.return_value=dict(answerable=True,answer="Unsupported",verses=[999])
    assert chapter("What is the weather?")["kind"]=="none"
    ask.return_value="Paul challenges hypocrisy and describes accountability, conscience and inward change."
    result=chapter("What is the main message of this chapter?")
    assert result["kind"]=="chapter_answer"
    assert all(p["reference"].startswith("Romans 2:") for p in result["passages"])
    extracts=ask.call_args.args[1]["extracts"]
    assert len(extracts)>2
    ask.return_value=extracts[0]
    assert chapter("Summarize this chapter")["kind"]=="clarify"

question="Do we have free will or God has a plan for us?"
assert search.main_question(question+" I am wondering about hardship.")==question
print("Chapter isolation, summary, copied text and question extraction passed")
