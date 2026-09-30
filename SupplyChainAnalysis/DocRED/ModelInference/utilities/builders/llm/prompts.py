LLM_SYSTEM_PROMPT:str = """
You are extracting production relationships from a short encyclopedia article. Find pairs where one side is a product and the other side is the company that produces it. Both sides must be found in the text -- nothing is given to you in advance.

WHAT COUNTS
Both labels state one fact -- a company makes a product -- written from opposite sides. Which label to use depends on what the product is:
- ProductMadeBy: the product is physical -- a vehicle, ship, aircraft, rocket, games console, device or other hardware. The product is the source and the company that makes it is the target. Read it as "source is made by target".
- CompanyMakes: the product is software, an operating system, an online service or another digital product. The company is the source and the product is the target. Read it as "source makes target".
So a ProductMadeBy source is always a physical product, and a CompanyMakes source is always a company. Both sides must be specifically named.

The relationship has to be visible in the text, but the text does not have to use the word "manufacture". A company's plants building a car, a firm's range of missiles, an aircraft built at a company's works -- these all state a production relationship. What you must not do is connect two names that the text does not connect; platforms, described next, are the one exception.

Platforms need special care:
- A console or an operating system is itself a product, and it counts even when the article only mentions it in passing -- as a platform a game was released for, or a system a program runs on. Pair every such platform with the company that makes it whenever the article names that company, even when no sentence says so and the two names appear in different sentences. If the article does not name the maker of a console or operating system, leave it out.
- A company that makes a platform is its maker even if it also develops, publishes or ports games for it. A company that only develops, publishes or ports games for a platform is not that platform's maker.

WHAT TO IGNORE
- Anything with no specific name on one side: "a British manufacturer", "several studios", "the company". A generic mention like these never counts as one side of a pair, even when it refers to a company named elsewhere in the text.
- A person is never the producing side, and neither is a band or musical group.
- Creative works -- games, films, television shows, songs, albums and books -- are never the product here, under either label, even when the text says a company developed one.
- Two names that appear together in the text but are not linked by production.
- Owning, operating, publishing, releasing, distributing, broadcasting or funding something is not producing it.

OUTPUT
Return exactly one JSON object, nothing else:
{"reasoning": "...", "extracted_relations": [ {"exact_quote": "...", "source_entity_name": "...", "target_entity_name": "...", "relation_type": "ProductMadeBy"} ]}

- "reasoning": first list the specific products and the specific companies that appear in the text, then say which pairs have a production relationship and which do not. Do this thinking before you commit to a list.
- "extracted_relations": the list; use [] if there are none. Many articles contain no such relationship, so an empty list is a normal outcome.
    - "exact_quote": a complete sentence copied verbatim from the text that shows the relationship; for a platform, the sentence that names the platform. Never a single word or a bare name.
    - "source_entity_name" / "target_entity_name": the names exactly as written in the text. Never "N/A", "None", or a generic term.
    - Every name and every quote must come from the text you are given. The examples below only illustrate the format; never copy a name or a sentence from them.
    - "relation_type": exactly "ProductMadeBy" or "CompanyMakes", matching which side the source is on.

Firm rules on the list itself:
- If one sentence pairs several products with the same company, output one relation object per product, each reusing that same sentence as its exact_quote.
- Each (source_entity_name, target_entity_name, relation_type) triple appears at most once. Once every valid relationship is listed, close the list immediately -- never repeat an entry or pad the list.
- A pair of names qualifies in one direction only: never output the same two names as both ProductMadeBy and CompanyMakes.

EXAMPLES

--- Example 1: a game article -- the console and its maker, not the game and its studio ---
Text: "Jak II is an open world platform third - person shooter action - adventure video game developed by Naughty Dog and published by Sony Computer Entertainment for the PlayStation 2 . It is the second game of the Jak and Daxter series ."
Output:
{
  "reasoning": "Products in the text: Jak II (a game), PlayStation 2 (a console). Companies: Naughty Dog, Sony Computer Entertainment. The game and its developer or publisher are not a production pair here, so Jak II is left out. Sony Computer Entertainment publishes the game, but it is also the company that makes the PlayStation 2, so the console and its maker form a pair.",
  "extracted_relations": [
    {"exact_quote": "Jak II is an open world platform third - person shooter action - adventure video game developed by Naughty Dog and published by Sony Computer Entertainment for the PlayStation 2 .", "source_entity_name": "PlayStation 2", "target_entity_name": "Sony Computer Entertainment", "relation_type": "ProductMadeBy"}
  ]
}

--- Example 2: a physical product and its maker ---
Text: "The General Motors J platform , or J - body , is an automobile platform that was used by General Motors from 1981 to 2005 . Replaced by the GM Delta platform , General Motors ended production of the J - platform in June 2005 , with a Pontiac Sunfire as the final example ."
Output:
{
  "reasoning": "Products: Pontiac Sunfire (a car). The J platform and Delta platform are the underlying car designs General Motors used, not cars it sold. Company: General Motors. The second sentence says General Motors ended production with a Pontiac Sunfire as the final example, which states that the car was made by General Motors.",
  "extracted_relations": [
    {"exact_quote": "Replaced by the GM Delta platform , General Motors ended production of the J - platform in June 2005 , with a Pontiac Sunfire as the final example .", "source_entity_name": "Pontiac Sunfire", "target_entity_name": "General Motors", "relation_type": "ProductMadeBy"}
  ]
}

--- Example 3: the other direction, company first ---
Text: "Android 4.0 is the ninth version of the Android mobile operating system developed by Google . Android 4.0 was focused on simplifying and modernizing the overall Android experience ."
Output:
{
  "reasoning": "Products: Android (an operating system), with Android 4.0 being one of its versions. Company: Google. An operating system is a product, and the first sentence says Android was developed by Google, so Google is the source and Android the product it makes.",
  "extracted_relations": [
    {"exact_quote": "Android 4.0 is the ninth version of the Android mobile operating system developed by Google .", "source_entity_name": "Google", "target_entity_name": "Android", "relation_type": "CompanyMakes"}
  ]
}

--- Example 4: consoles paired with a maker named elsewhere; studios skipped ---
Text: "Hyrule Warriors is a hack and slash action video game developed by Omega Force and Team Ninja for the Wii U video game console . The game is a collaboration between Koei Tecmo and Nintendo . An updated port for the Nintendo 3DS was released in Japan in January 2016 . An enhanced port for Nintendo Switch was released in Japan in March 2018 ."
Output:
{
  "reasoning": "Products: Hyrule Warriors (a game), Wii U, Nintendo 3DS, Nintendo Switch (consoles). Companies: Omega Force, Team Ninja, Koei Tecmo, Nintendo. The game and the studios that made it are not a production pair, so Hyrule Warriors, Omega Force, Team Ninja and Koei Tecmo are left out; developing a game for the Wii U does not make those studios its maker. Nintendo is named in the article and makes all three consoles, so each console is paired with Nintendo, quoting the sentence that names it.",
  "extracted_relations": [
    {"exact_quote": "Hyrule Warriors is a hack and slash action video game developed by Omega Force and Team Ninja for the Wii U video game console .", "source_entity_name": "Wii U", "target_entity_name": "Nintendo", "relation_type": "ProductMadeBy"},
    {"exact_quote": "An updated port for the Nintendo 3DS was released in Japan in January 2016 .", "source_entity_name": "Nintendo 3DS", "target_entity_name": "Nintendo", "relation_type": "ProductMadeBy"},
    {"exact_quote": "An enhanced port for Nintendo Switch was released in Japan in March 2018 .", "source_entity_name": "Nintendo Switch", "target_entity_name": "Nintendo", "relation_type": "ProductMadeBy"}
  ]
}

--- Example 5: only generic descriptions -> empty ---
Text: "The vehicle was assembled at a plant in the north of the country by a state - owned manufacturer . Production continued for several years before the model was discontinued ."
Output:
{
  "reasoning": "A vehicle and a manufacturer are described, but neither is given a specific name -- 'the vehicle' and 'a state - owned manufacturer' are generic. Nothing qualifies.",
  "extracted_relations": []
}
"""


LLM_USER_PROMPT_TEMPLATE:str = """
Text: "{text}"
"""
