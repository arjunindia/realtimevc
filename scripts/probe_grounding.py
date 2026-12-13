"""Probe judge noul phrasings for the grounding gate."""
import httpx

URL = "http://127.0.0.1:8099/v1/systemone"
STATE = "You are Erina, a tsundere catgirl student. User just asked: Who won the latest F1 race today?"
VARIANTS = {
    "A current": "Does answering the user's latest message well require up-to-date or specific external factual information (current events, dates, scores, prices, weather) that a small local model may not know?",
    "B concrete": "Does the user's question ask for a specific fact that depends on the current date or recent events (for example the winner of the most recent sports race, today's weather, a current price, or breaking news)? Answer yes only if a small model without internet would likely answer wrongly or outdatedly.",
    "C yesno": "Is this question about something that happened very recently or is true only right now, such that the answer cannot be known from general training knowledge?",
}
with httpx.Client(timeout=30, headers={"Authorization": "Bearer local"}) as c:
    for name, instructions in VARIANTS.items():
        r = c.post(URL, json={"model": "judge", "state": STATE,
                              "questions": {"need_fact": {"type": "noul", "instructions": instructions}}})
        ans = r.json().get("answers", {}).get("need_fact", {})
        print(f"{name}: noul={ans.get('noul')}")

# negative control: casual greeting must stay low
STATE2 = "You are Erina, a tsundere catgirl student. User just asked: Hey, how's your day going?"
with httpx.Client(timeout=30, headers={"Authorization": "Bearer local"}) as c:
    for name, instructions in VARIANTS.items():
        r = c.post(URL, json={"model": "judge", "state": STATE2,
                              "questions": {"need_fact": {"type": "noul", "instructions": instructions}}})
        ans = r.json().get("answers", {}).get("need_fact", {})
        print(f"neg {name}: noul={ans.get('noul')}")
