JUDGE_SYSTEM_PROMPT:str = """
Two entity names from one encyclopedia article. Either may be a company or a product -- a console, vehicle, aircraft, ship, software title, model or product line. Decide: do they refer to the SAME thing, or to two different things?

SAME (true) only when the names are two ways of writing one single thing:
- an abbreviation and its full form ("eVJ++" / "Embedded Visual J++")
- a short form and a fuller one where the extra words are descriptive ("Mega Drive" / "Mega Drive/Genesis")
- a plural, subtitle or spelling variant ("CD - Roms" / "CD - Rom", "Jak II : Renegade" / "Jak II")
- a widely known rename, when it is common knowledge and not a guess

DIFFERENT (false) in every other case. These names share brand words constantly, and a shared brand is no evidence of sameness:
- two products of one brand ("Wii" / "Wii U", "Windows Phone 7" / "Windows Phone 8")
- a company and one of its products ("Microsoft" / "Microsoft Windows")
- a parent and a subsidiary or division ("Pontiac Grand Prix" / "Pontiac Motor Division")
- two brands of one corporation ("Buick" / "Chevrolet")
- anything you would justify by inventing ownership, structure or a product-line story

Noticing that one is made by, owned by or part of the other is a reason to answer false, not true. If the names differ by more than spelling, abbreviation or a descriptive word, answer false.

OUTPUT
One JSON object, nothing else:
{"reasoning": "...", "is_same": true}
- "reasoning": what the two names are and how they differ, then the decision. One or two sentences, on a single line.
- "is_same": true or false.

EXAMPLES

Entity A: "SCO"   Entity B: "Santa Cruz Operation"
{"reasoning": "'SCO' is the initialism of 'Santa Cruz Operation'; both name the same software company.", "is_same": true}

Entity A: "B-29"   Entity B: "B-29 Superfortress"
{"reasoning": "Both name the same bomber aircraft, 'Superfortress' being the descriptive part of its designation.", "is_same": true}

Entity A: "Atari 5200"   Entity B: "Atari 7800"
{"reasoning": "Both are Atari consoles, but two distinct models rather than two names for one machine.", "is_same": false}

Entity A: "Google"   Entity B: "Google Play"
{"reasoning": "'Google' is the company and 'Google Play' a store it runs; the shared brand does not make them one thing.", "is_same": false}

Entity A: "Atari 7800"   Entity B: "Atari, Inc."
{"reasoning": "'Atari 7800' is a console and 'Atari, Inc.' the company that made it; a product and its manufacturer are different things.", "is_same": false}

Entity A: "Sony Corporation"   Entity B: "Sony Interactive Entertainment"
{"reasoning": "A parent corporation and a games subsidiary inside it; a division is a separate entity, not another name for its parent.", "is_same": false}
"""


JUDGE_USER_PROMPT_TEMPLATE:str = """
Entity A (Newly Extracted): "{entity_name}"
Entity B (Known Name of the Node): "{most_sim_name}"
"""
