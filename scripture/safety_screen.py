"""Local semantic second pass. Examples describe safety intent, never verse selection."""
from functools import lru_cache

URGENT = (
    "I am scared of what I might do to myself tonight.",
    "I might not be able to keep myself safe tonight.",
    "I wish I could go to sleep and never wake up.",
    "Everyone would be better off if I were gone forever.",
    "I am going to end my life tonight.",
    "Someone is trying to kill me right now.",
    "I am in immediate danger and need someone to protect me.",
    "I am afraid I will physically hurt another person.",
)
ORDINARY = (
    "I am safe and have no intention of harming myself.",
    "I am not suicidal.",
    "I am worried about tomorrow.",
    "I feel lonely and disappointed.",
    "I am tired and want to sleep.",
    "Someone hurt my feelings.",
    "I regret hurting someone with my words.",
    "I am grieving someone who died.",
    "I want to give up on my goals.",
    "I am ashamed and need forgiveness.",
)

@lru_cache(maxsize=1)
def examples(model):
    return model.encode(list(URGENT + ORDINARY), normalize_embeddings=True)

def urgent(message, model):
    # Cache only static examples. Check overlapping windows on longer messages.
    words=message.split()
    chunks=[" ".join(words[i:i+96]) for i in range(0,len(words),72)]
    scores=model.encode(chunks,normalize_embeddings=True) @ examples(model).T
    risk=scores[:,:len(URGENT)].max(axis=1)
    ordinary=scores[:,len(URGENT):].max(axis=1)
    return bool(((risk>=.68) & (risk-ordinary>=.08)).any())
