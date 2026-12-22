"""Conservative checks on generated text. No topical verse mappings."""
import re
from difflib import SequenceMatcher

def words(text):
    return re.findall(r"[a-z]+",text.casefold())

def repeats(a,b):
    x,y=words(a),words(b)
    if not x or not y:
        return True
    match=SequenceMatcher(None,x,y,autojunk=False)
    return (match.ratio()>.69 or match.find_longest_match().size>=min(8,len(y))
            or len(set(x)-set(y))<3)

def review(note,source,profile,message,previous):
    if set(note)!={"meaning","application"}:
        return "Use only the two requested fields."
    meaning,action=note["meaning"],note["application"]
    for value, personal in ((meaning,False),(action,True)):
        issue = review_meaning(value, source, profile, message, personal)
        if issue:
            return issue
    if repeats(action,meaning) or any(repeats(action,p['commentary']['application']) for p in previous):
        return "Offer a different practical step specific to this teaching."
    if not re.search(r"\byou(?:r|rself)?\b",action,re.I):
        return "Address the reader directly."
    return ""


def review_meaning(value, source, profile, message, personal=False):
    if not isinstance(value,str) or not 22<=len(value.strip())<=550:
        return "Use complete short sentences."
    if re.search(r'["“”<>]|\d+:\d+|https?://|\b(guarantee\w*|you must|you will|God told|God says you|certainly will)\b',value,re.I):
        return "Avoid quotations, commands, promises and extra citations."
    voice = value
    if personal:
        voice = re.sub(r"^I(?= can imagine\b|[’']m sorry\b| am sorry\b)", "", value)
    if re.search(r"\b(?:I|myself|my)\b",voice) or (len(words(message))>=6 and repeats(value,message)):
        return "Do not repeat the reader. Address them as you, not as the speaker."
    if re.search(r"\b(?:input|instructions?|the reader|the speaker|the user|return json|target verse|myself|my)\b",value,re.I):
        return "Write directly to the person and avoid editorial language."
    if repeats(value,source["target"]):
        return "Explain the underlying principle in original words, without restating scripture."
    # Check possessive claims against the original situation.
    other=set(words(profile["others"]+" "+profile["longing"]+" "+message))
    owned=set(re.findall(r"\bmy\s+([a-z]+)",message.lower()))
    for item in re.findall(r"\byour\s+(?:(?:current|own|existing|material|personal|present)\s+)*([a-z]+)",value.lower()):
        if item in other-owned and len(item)>2:
            return "Do not attribute other people's circumstances or desired things to the reader."
    return ""
