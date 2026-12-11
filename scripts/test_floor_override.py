from rtchat_adapters.julia_judge import _floor_override

a = {"floor": {"choice": "carry_on", "probabilities": {"carry_on": 0.7, "yield": 0.1, "finish_first": 0.2}}}
print(_floor_override('Erina is saying: "hi" Over it, the user is saying: "hey no no stop"', a))
print(_floor_override('the user is saying: "mm-hm yeah"', a))
print(_floor_override('the user is saying: "I want to talk about something else"', a))
