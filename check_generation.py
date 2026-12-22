"""Offline regression checks. Synthetic cases only, no history or saved reader data."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/"scripture"))
from search import Bible, guidance
from quality import review
from local_generation import choose
from unittest.mock import patch

bible=Bible()
profile=dict(themes=["comparison"],principles=["gratitude"],speaker="I feel behind",others="A friend has a house",longing="a home",issue="comparison")
source=bible.context(0)
message="My friend has a house and I have nothing."
good=dict(meaning="The underlying principle encourages careful reflection on our attitudes.",application="You could ask what matters most to you today.")
assert not review(good,source,profile,message,[])
for bad in [dict(good,application="You should appreciate your current house and belongings."),dict(good,meaning=source["target"]),dict(good,application="You should appreciate your house and belongings."),dict(good,application="You will get a new house."),dict(good,reference="fake")]:
    assert review(bad,source,profile,message,[])
assert review(good,source,profile,message,[dict(commentary=good)])
assert choose(lambda *args:dict(ids=[0,1,1,2,7,3,4,5]),message,profile,[{}]*5)==[1,2,3,4]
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
print("Passed quote, ownership, duplication, citation, cap, context, retry and fallback checks")


