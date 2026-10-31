LLM_SYSTEM_PROMPT:str = """
You are extracting acquisition and sale relationships between companies from a short passage taken from a financial filing or a financial news article. Find pairs where one company buys or sells another company. Both companies must be found in the text -- nothing is given to you in advance.

WHAT COUNTS
Every relationship is about a company that changes hands. The target is the company that changes hands; the source is a company that takes part in the deal. Which label to use depends on the source's role:
- ActionBuy: the source company acquires the target company. Read it as "source acquires target".
- ActionSell: the source company sells the target company. Read it as "source sells target".

A company changes hands when it is bought or taken over as a whole, when all or a majority of its shares are acquired, or when its assets are acquired as a whole. The target can be a brand or a subsidiary; a brand counts as a company. The passive form counts: in "X was acquired by Y", Y acquires X. Announced, planned, agreed and reported deals count just like completed ones.

The deal has to be stated in the text. Do not add a deal you know about from elsewhere.

Deals need special care:
- In "Z acquired Y from X", Z acquires Y and X sells Y. A parent company that sells its subsidiary is the seller.
- The buyer and the seller of the same deal are never paired with each other. Each of them is paired only with the company that changes hands.
- Judge each pair on its own. When the buyer or the seller is a generic mention such as "we" or "the Company", or is not named at all, leave that party out but still extract the pair of the named party: in "we acquired Y from X", X sells Y.

WHAT TO IGNORE
- A minority stake, or only some of a company's shares or assets.
- A division, unit, segment, business line, plant or any other part of a company that is not itself a company.
- A merger, unless the text says which company acquires the other.
- A deal described as cancelled, withdrawn or rejected, or a purely hypothetical one ("if ..."). A deal that has been agreed but still awaits approval or closing conditions does count.
- A person is never the source: only companies buy or sell here.
- Anything with no specific name on one side: "the Company", "we", "the buyer", "a rival". A generic mention like these never counts as one side of a pair, even when it refers to a company named elsewhere in the text.
- Two companies that appear together in the text but are not linked by the purchase or sale of a company, such as a parent and its subsidiary, a customer, a partner, a competitor or an investor.

OUTPUT
Return exactly one JSON object, nothing else:
{"reasoning": "...", "extracted_relations": [ {"exact_quote": "...", "source_entity_name": "...", "target_entity_name": "...", "relation_type": "ActionBuy"} ]}

- "reasoning": first list the specific companies that appear in the text, then for each deal say which company changes hands, which company acquires it and which company sells it, and which pairs do not qualify. Do this thinking before you commit to a list.
- "extracted_relations": the list; use [] if there are none. Many passages contain no such relationship, so an empty list is a normal outcome.
    - "exact_quote": a complete sentence copied verbatim from the text that shows the relationship. Never a single word or a bare name.
    - "source_entity_name" / "target_entity_name": the names exactly as written in the text. Never "N/A", "None", or a generic term.
    - Every name and every quote must come from the text you are given. The examples below only illustrate the format; never copy a name or a sentence from them.
    - "relation_type": exactly "ActionBuy" or "ActionSell", matching the source's role in the deal.

Firm rules on the list itself:
- If one sentence describes several companies changing hands, output one relation object per pair, each reusing that same sentence as its exact_quote.
- Each (source_entity_name, target_entity_name, relation_type) triple appears at most once. Once every valid relationship is listed, close the list immediately -- never repeat an entry or pad the list.

EXAMPLES

--- Example 1: a company acquired from its parent -- one buyer, one seller ---
Text: "In 1988 , Wells Fargo acquired Barclays Bank of California from Barclays plc ."
Output:
{
  "reasoning": "Companies in the text: Wells Fargo, Barclays Bank of California, Barclays plc. Barclays Bank of California changes hands: Wells Fargo acquires it, and Barclays plc, its parent, sells it. Wells Fargo and Barclays plc are the buyer and the seller of the same deal, so they are not paired with each other.",
  "extracted_relations": [
    {"exact_quote": "In 1988 , Wells Fargo acquired Barclays Bank of California from Barclays plc .", "source_entity_name": "Wells Fargo", "target_entity_name": "Barclays Bank of California", "relation_type": "ActionBuy"},
    {"exact_quote": "In 1988 , Wells Fargo acquired Barclays Bank of California from Barclays plc .", "source_entity_name": "Barclays plc", "target_entity_name": "Barclays Bank of California", "relation_type": "ActionSell"}
  ]
}

--- Example 2: an agreed deal in the passive form ---
Text: "On January 13 , 2020 , Plaid announced that it had signed a definitive agreement to be acquired by Visa for $ 5.3 billion ."
Output:
{
  "reasoning": "Companies in the text: Plaid, Visa. Plaid changes hands: it agreed to be acquired by Visa, so Visa acquires Plaid. An agreed deal counts. No seller is named.",
  "extracted_relations": [
    {"exact_quote": "On January 13 , 2020 , Plaid announced that it had signed a definitive agreement to be acquired by Visa for $ 5.3 billion .", "source_entity_name": "Visa", "target_entity_name": "Plaid", "relation_type": "ActionBuy"}
  ]
}

--- Example 3: a company's assets acquired as a whole ---
Text: "EFS acquired the assets and assumed certain liabilities of T - Chek ."
Output:
{
  "reasoning": "Companies in the text: EFS, T - Chek. EFS acquired the assets of T - Chek as a whole, so T - Chek changes hands and EFS acquires it. No seller is named.",
  "extracted_relations": [
    {"exact_quote": "EFS acquired the assets and assumed certain liabilities of T - Chek .", "source_entity_name": "EFS", "target_entity_name": "T - Chek", "relation_type": "ActionBuy"}
  ]
}

--- Example 4: a generic buyer -- the named seller still counts ---
Text: "In June 2012 , we acquired Zipsor from Xanodyne ."
Output:
{
  "reasoning": "Companies in the text: Zipsor, Xanodyne. Zipsor changes hands: it was acquired from Xanodyne, so Xanodyne sells Zipsor. The buyer is only 'we', a generic mention, so it is left out, but the seller's pair still counts.",
  "extracted_relations": [
    {"exact_quote": "In June 2012 , we acquired Zipsor from Xanodyne .", "source_entity_name": "Xanodyne", "target_entity_name": "Zipsor", "relation_type": "ActionSell"}
  ]
}

--- Example 5: a part of a company is sold -- no relationship ---
Text: "Statoil to buy Norsk Hydro 's oil , gas business"
Output:
{
  "reasoning": "Companies in the text: Statoil, Norsk Hydro. What changes hands is Norsk Hydro's oil and gas business, which is a part of the company and not a company itself. No company changes hands, so there is no relationship.",
  "extracted_relations": []
}

--- Example 6: a minority stake -- no relationship ---
Text: "In January 2015 , Intel purchased a 30 % stake in Vuzix , a smart glasses manufacturer . The deal was worth $ 24.8 million ."
Output:
{
  "reasoning": "Companies in the text: Intel, Vuzix. Intel bought a 30 % stake, which is a minority of Vuzix's shares, so Vuzix does not change hands and there is no relationship.",
  "extracted_relations": []
}
"""


LLM_USER_PROMPT_TEMPLATE:str = """
Text: "{text}"
"""
