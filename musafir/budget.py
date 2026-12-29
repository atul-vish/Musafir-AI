"""Says whether the plan fits the budget. The LLM's own claims can be wrong."""

import re

AMOUNT = r"(\d+(?:,\d+)*(?:\.\d+)?)\s*(lakhs?\b|lacs?\b|k\b|thousands?\b)?"
BUDGET = re.compile(
    rf"{AMOUNT}(?=\s*budget)|(?:under|within|below|budget(?:\s+of|\s+is)?)\s*:?\s*"
    rf"(?:₹|\$|€|£|INR|USD|EUR|GBP|Rs\.?)?\s*{AMOUNT}",
    re.I,
)
LAKH = re.compile(r"(\d+(?:\.\d+)?)\s*(?:lakhs?|lacs?)\b", re.I)
# The rest of a claim, such as "a ₹2,00,000 budget".
REST = r"(?:[^.,;\n—–]|(?<=\d)[.,](?=\d))*?\bbudget\b(?![‑-])"
# Claims that can be cut out and leave a whole sentence behind.
ADDED = re.compile(
    r"(?:[,;]| -| *[—–])? *(?:\ball )?\b(?:while \w+ing (?:comfortably )?(?:within|under)"
    rf"|without (?:breaking|exceeding)){REST}",
    re.I,
)
PHRASE = re.compile(
    rf" *(?:\bto (?:stay|keep|fit) )?\b(?:comfortably )?(?:within|under)\b{REST}", re.I
)
CLAIM = re.compile(rf"\b(?:within|under|fits?|stays?)\b{REST}|\blakhs?\b", re.I)


def read_budget(request: str) -> float | None:
    """The most the whole trip may cost, or None if the request doesn't say."""
    if re.search(r"per (person|head|day|night)", request, re.I):
        return None
    if lakh := LAKH.search(request):
        return float(lakh[1]) * 100_000
    for match in BUDGET.finditer(request):
        number, unit = match[1] or match[3], (match[2] or match[4] or "").lower()
        amount = float(number.replace(",", "")) * (1000 if unit == "k" or unit.startswith("thousand") else 100_000 if unit else 1)
        if amount >= 100:  # not "under 10 days"
            return amount
    return None


def check_budget(request: str, itinerary: str) -> tuple[str, bool]:
    """A line comparing the trip total with the budget, and whether it fits."""
    budget = read_budget(request)
    if not budget:
        return "", True
    total = re.search(r"\*\*Trip total: ([A-Z]{3})? ?([\d,]+)", itinerary)
    if not total:
        return (
            f"**Budget:** the costs could not be totalled, so check them against "
            f"your budget of {budget:,.0f}.",
            False,
        )
    currency, cost = total[1] or "", float(total[2].replace(",", ""))
    money = lambda amount: f"{currency} {amount:,.0f}".strip()
    if cost > budget:
        return (
            f"**Budget:** this plan comes to {money(cost)}, which is "
            f"**{money(cost - budget)} over** your budget of {money(budget)}.",
            False,
        )
    if "not including the rail pass" in itinerary:
        return (
            f"**Budget:** {money(cost)} of your {money(budget)} is used before "
            "the rail pass, so check its price.",
            False,
        )
    return (
        f"**Budget:** this plan comes to {money(cost)}, within your budget of "
        f"{money(budget)}.",
        True,
    )


def remove_claims(text: str, whole_sentences: bool = False) -> str:
    """Take out what says the trip fits the budget. whole_sentences drops a
    sentence that can't be trimmed, for the summary."""
    text = ADDED.sub("", text)
    if not whole_sentences:
        return PHRASE.sub("", text)
    return "\n".join(
        " ".join(
            sentence
            for sentence in re.split(r"(?<=[.!?]) +", line)
            if not CLAIM.search(sentence)
        )
        for line in text.split("\n")
    )
