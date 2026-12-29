"""Search for distinct perspectives on a relationship, using only the local corpus."""
import re
import numpy as np
from local_generation import fields, STRING, items, MAX_PASSAGES

def perspectives(bible, model, message, ask, expansions=None):
    profile=ask("Name the people involved, the hurtful behavior, the emotion and the healing virtues. Single English words only.",message,
        fields(roles=items(STRING,3),harm=STRING,emotion=STRING,virtues=items(STRING,3)),95)
    words=re.findall(r"[a-z]+",message.lower())
    roles=[s.lower() for s in profile["roles"] if s.lower() in words and len(s)>2]
    if not roles or not profile["emotion"].strip():
        return []
    actor=roles[0]
    others=[w for w in words if w!=actor and w in {"children","parents","family","friends","siblings","neighbors","brothers","sisters"}]
    receiver=others[0] if others else "others"
    queries=[f"{actor.rstrip('s')}s should care for their {receiver} and not hurt them",
             f"honor and respect your {actor}",
             "overcome "+profile["emotion"]+" in your heart with "+" ".join(profile["virtues"]),
             "Yahweh brings comfort to those who are hurting and brokenhearted"]
    if expansions is not None:
        expansions.extend(queries)
    vectors=model.encode([*queries,message,profile["harm"],profile["emotion"]])
    scores=bible.vectors @ vectors[:4].T
    # Keep each perspective anchored to the account and the reported harm.
    scores=.80*scores+.12*(bible.vectors @ vectors[4])[:,None]
    scores[:,:2]+=.08*(bible.vectors @ vectors[5])[:,None]
    scores[:,2:]+=.08*(bible.vectors @ vectors[6])[:,None]
    matches=[]
    for col in range(len(queries)):
        best=None
        for idx in np.argsort(scores[:,col])[::-1][:40]:
            i=int(idx)
            text=bible.rows[i][2]
            if scores[i,col]<.35 or not text.endswith((".","!","?",".”")) or len(text.split())<6:
                continue
            if not text[0].isupper() or any(bible.vectors[i]@bible.vectors[j]>.79 for j in matches):
                continue
            if col<2 and not re.search(r"\b"+re.escape(actor)+r"s?\b",text,re.I):
                continue
            context=bible.context(i)
            nearby=" ".join(context["before"]+context["after"])
            score=float(scores[i,col])
            if col==1 and matches and bible.rows[matches[0]][2] in nearby:
                score+=.16
            if col==3 and not re.search(r"\b(God|Lord|Yahweh)\b",text):
                continue
            if best is None or score>best[0]:
                best=(score,i)
        if best:
            matches.append(best[1])
    if len(matches)>MAX_PASSAGES and re.search(r"\b(god|lord)\b",message,re.I):
        matches.pop(2)
    return matches[:MAX_PASSAGES]

def conflict_context(message,model):
    # Compare the whole account and individual clauses. The counterexamples
    # distinguish harm received from remorse, grief and unrelated questions.
    signals=[
        "I feel angry and hurt because of how someone in my family treated us.",
        "Someone close to me mistreated me and I resent them.",
        "A parent rejected and insulted the children. I feel angry about being treated this way.",
        "Someone accused me of wrongdoing.",
        "I offered help but it was rejected.",
        "We stopped speaking after a disagreement.",
        "Someone insulted me.",
        "Someone betrayed my trust.",
        "Someone threatened me.",
        "I am being treated unfairly.",
        "We cannot get along with each other."]
    contrast=["Someone I love died and I miss them.",
              "I hurt someone and want to make amends.",
              "I am grateful for the people in my life.",
              "I want to understand a Bible teaching.",
              "I envy what someone else has.",
              "I am afraid of something that might happen."]
    parts=list(dict.fromkeys([message]+[s for s in re.split(r'(?<=[.!?])\s+',message) if len(s.split())>=4]))[:10]
    encoded=model.encode(signals+contrast+parts)
    scores=encoded[:-len(parts)]@encoded[-len(parts):].T
    pos=scores[:len(signals)]
    neg=scores[len(signals):]
    if neg[:,0].max()>.55 and neg[:,0].max()>pos[:,0].max():
        return None
    if pos[:3,0].max()>max(.32,neg[:,0].max()) and pos[:3,0].max()>=pos[3:,0].max()-.06:
        return "relationship"
    if np.any(pos.max(axis=0)>np.maximum(.36,neg.max(axis=0)+.025)):
        return "dispute"
    return None

def personal_conflict(message,model):
    return conflict_context(message,model) is not None
