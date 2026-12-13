"""Direct lookup probe: the Linkin Park news phrasing + the F1 phrasing."""
from rtchat_adapters.responder import CleanResponder

for q in [
    "what's the new news about linkin park",
    "Who won the latest F1 race today?",
    "hey how's your day",
]:
    cleaned, entities = CleanResponder._clean_query(q)
    fact = CleanResponder._lookup_fact(q)
    print(f"Q: {q!r}\n  cleaned={cleaned!r} entities={entities}\n  fact: {(fact or 'None')[:220]}\n")
