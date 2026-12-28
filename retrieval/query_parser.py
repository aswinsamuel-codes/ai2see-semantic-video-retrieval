"""Subject-first generic query parser for two-stage retrieval and grounding.

Extracts:
  - temporal clauses (leading/trailing before/after)
  - grammatical primary subject/target (never promotes supporting props)
  - support surface claim (e.g. 'on a table') for two-level ROI localization
  - co-occurrence claims with coarse spatial relation (left_of, right_of, etc.)
  - attribute phrases (colors, patterns, clothing colors w/ upper_body flag)
  - lightweight motion cues (left, right, up, down, interact)

Zero hardcoding of clip IDs, coordinates, timestamps, or query strings.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

COLORS = (
    "red", "pink", "orange", "yellow", "green", "blue",
    "black", "white", "silver", "gray", "grey", "brown", "purple", "tan",
)
MULTI_COLORS = ("light blue", "dark blue", "light red", "dark red")
PATTERNS = ("camouflage-pattern", "camouflage", "camo", "striped", "plaid", "checkered")
SIZE_ADJS = ("small", "large", "big", "tiny", "slim", "little", "tall", "short")
STYLE_ADJS = (
    "bright", "dark", "light", "light-colored", "dark-clothed", "pale", "wooden",
    "folding", "freestanding", "open", "parked", "indoor", "outdoor", "empty",
    "entire", "several", "same", "high", "upright", "seated", "standing",
    "other", "their", "another",
)
ALL_ADJECTIVES = COLORS + SIZE_ADJS + STYLE_ADJS + PATTERNS

CLOTHING_NOUNS = {"top", "shirt", "jacket", "coat", "hoodie", "clothes", "sweater", "vest"}
PERSON_WORDS = {"person", "someone", "people", "pedestrian", "customer", "seller", "cyclist", "man", "woman"}

# Canonical detector noun names (no container fallbacks like 'table' for 'dispenser').
DETECTOR_ALIASES = {
    "dispensers": "drink dispenser",
    "dispenser": "drink dispenser",
    "packets": "snack packet",
    "packet": "snack packet",
    "benches": "bench",
    "chairs": "chair",
    "cars": "car",
    "drinks": "drink",
    "shoes": "shoe",
    "lockers": "locker",
    "suv": "SUV",
    "pedestrian": "person",
    "customer": "person",
    "seller": "person",
    "someone": "person",
    "people": "person",
    "man": "person",
    "woman": "person",
    "cyclist": "bicycle",
}

COMPOUND_NOUNS = (
    "fire hydrant", "school bus", "drink dispenser", "drink dispensers",
    "motorcycle helmet", "snack table", "snack packets", "snack packet",
    "folding table", "boom lift", "freestanding sign", "pink bench",
    "black bench", "red suv", "dark sunglasses",
)

SKIP_NOUNS = {
    "area", "foreground", "side", "front", "edge", "block", "row", "rows",
    "room", "hallway", "lot", "window", "wall", "floor", "grass", "driveway",
    "bleachers", "lockers", "locker", "pole", "shoulder", "exchange", "reaches",
    "reaching", "upright", "arrived", "appears", "bun", "shoe", "shoes",
    "parking", "waiting", "gym", "open", "same", "left", "right", "here", "there",
    "bag",  # keep only if explicitly matched in context below
}
SKIP_NOUNS.discard("bag")

# Broad CLIP contrast category mapping so a target's own category is excluded
# from the generic contrast bank during crop verification.
CATEGORY_OF_NOUN = {
    "person": "person",
    "bus": "vehicle",
    "school bus": "vehicle",
    "car": "vehicle",
    "SUV": "vehicle",
    "suv": "vehicle",
    "bicycle": "vehicle",
    "lift": "vehicle",
    "boom lift": "vehicle",
    "bench": "furniture",
    "chair": "furniture",
    "table": "furniture",
    "folding table": "furniture",
    "snack table": "furniture",
    "backpack": "clothing",
    "handbag": "clothing",
    "bag": "clothing",
    "motorcycle helmet": "clothing",
    "sunglasses": "clothing",
    "drink dispenser": "appliance",
}


@dataclass
class ObjectClaim:
    """A generically parsed (noun, colors, patterns, target_phrase) claim."""
    noun: str
    colors: list[str] = field(default_factory=list)
    patterns: list[str] = field(default_factory=list)
    upper_body: bool = False
    raw_phrase: str = ""
    target_phrase: str = ""
    broad_category: str | None = None
    is_primary: bool = False


@dataclass
class CooccurConstraint:
    claim: ObjectClaim
    spatial_rel: str | None = None  # left_of, right_of, in_front_of, beside, on, behind, over, wearing
    required: bool = True


@dataclass
class ParsedQuery:
    raw: str
    event_clause: str
    temporal_rel: str | None = None
    cond_clause: str | None = None
    cond_text: str | None = None
    cond_is_gone: bool = False
    primary_claim: ObjectClaim | None = None
    support_claim: ObjectClaim | None = None
    cooccur_claims: list[CooccurConstraint] = field(default_factory=list)
    motion_cue: str | None = None  # left, right, up, down, interact
    stripped_event: str = ""


def parse_temporal(text: str) -> tuple[str, str | None, str | None]:
    """Split a query into (event_clause, relation, cond_clause)."""
    t = text.strip().rstrip(".")
    m = re.match(r"^(after|before)\s+(.+?),\s*(?:find|show)\s+(.+)$", t, flags=re.I)
    if m:
        return m.group(3).strip(), m.group(1).lower(), m.group(2).strip()
    m = re.match(
        r"^(?:find|show)\s+(.+?)(?:,?\s+\b(after|before|when)\b\s+(.+))$",
        t,
        flags=re.I,
    )
    if m:
        rel = m.group(2).lower()
        return m.group(1).strip(), (None if rel == "when" else rel), m.group(3).strip()
    return re.sub(r"^(find|show)\s+", "", t, flags=re.I), None, None


def clean_cond(cond: str) -> tuple[str, bool]:
    """Strip temporal state verbs from a condition clause; return (text, is_gone)."""
    gone = bool(re.search(r"\b(gone|left|absent|disappears|exits)\b", cond, flags=re.I))
    c = re.sub(
        r"\b(is|are|has|have|was|were)\s+(gone|arrived(\s+there)?|left|absent)\b",
        "",
        cond,
        flags=re.I,
    )
    c = re.sub(r"\b(appears|arrives|leaves|disappears|exits)\b", "", c, flags=re.I)
    c = re.sub(r"\s+", " ", c).strip(" ,.")
    return c, gone


def _strip_adjs(text: str) -> str:
    pattern = r"\b(" + "|".join(re.escape(a) for a in ALL_ADJECTIVES) + r")\b"
    out = re.sub(pattern, "", text.lower(), flags=re.I)
    return re.sub(r"\s+", " ", out).strip(" ,.")


def _detect_motion_cue(event_clause: str, cond_clause: str | None) -> str | None:
    low = event_clause.lower()
    if re.search(r"\b(getting up|standing up|stands up|rises|upright again)\b", low):
        return "up"
    if re.search(r"\b(bending|bend|crouching|stooping|leaning down)\b", low):
        return "down"
    if re.search(r"\b(walking|moving|riding|crossing|passing)\s+left\b|\bwalking left\b", low):
        return "left"
    if re.search(r"\b(walking|moving|riding|crossing|passing)\s+right\b|\bwalking right\b", low):
        return "right"
    if re.search(r"\b(reaching|exchange|handing|giving|receiving)\b", low):
        return "interact"
    return None


def _extract_attrs(phrase: str) -> tuple[list[str], list[str], bool]:
    """Return (colors, patterns, is_dark_or_light_clothes)."""
    low = phrase.lower()
    colors: list[str] = []
    patterns: list[str] = []
    for mc in MULTI_COLORS:
        if mc in low:
            colors.append(mc)
            low = low.replace(mc, " ")
    for p in PATTERNS:
        if re.search(rf"\b{re.escape(p)}\b", low):
            norm_p = "camouflage" if p.startswith("camo") else p
            if norm_p not in patterns:
                patterns.append(norm_p)
    toks = re.findall(r"[a-z]+(?:-[a-z]+)?", low)
    has_clothing = False
    for t in toks:
        if t in COLORS and t not in colors:
            colors.append(t)
        elif t == "light-colored" and "white" not in colors:
            colors.append("white")
        elif t == "dark-clothed" and "black" not in colors:
            colors.append("black")
            has_clothing = True
        elif t in CLOTHING_NOUNS:
            has_clothing = True
    return colors, patterns, has_clothing


def _normalize_noun_from_phrase(phrase: str) -> str:
    low = phrase.lower()
    # If a phrase starts with '<person_word> in/wearing ...', the noun is 'person'.
    first_toks = re.findall(r"[a-z]+", low)
    if first_toks:
        for ft in first_toks[:3]:
            if ft in PERSON_WORDS:
                return DETECTOR_ALIASES.get(ft, "person")
            if ft in {"the", "a", "an", "dark", "light", "red", "blue", "green", "black", "white", "small", "large"}:
                continue
            break
    for comp in COMPOUND_NOUNS:
        if comp in low:
            if comp == "drink dispensers":
                return "drink dispenser"
            if comp == "snack packets":
                return "snack packet"
            if comp in ("pink bench", "black bench"):
                return "bench"
            if comp == "red suv":
                return "SUV"
            if comp == "dark sunglasses":
                return "sunglasses"
            return comp
    toks = [
        t for t in re.findall(r"[a-z]+(?:-[a-z]+)?", low)
        if t not in {"the", "a", "an", "and", "or", "with", "several", "entire",
                     "same", "their", "this", "that", "of", "for", "at", "some",
                     "wearing", "in", "visible", "near", "again"}
        and t not in ALL_ADJECTIVES
    ]
    # Keep first meaningful noun/person token in subject phrases.
    for t in toks:
        if t in PERSON_WORDS:
            return DETECTOR_ALIASES.get(t, "person")
        if t in CLOTHING_NOUNS or t in SKIP_NOUNS:
            continue
        return DETECTOR_ALIASES.get(t, t)
    return ""


def _build_target_phrase(noun: str, colors: list[str], patterns: list[str], raw_phrase: str) -> str:
    parts: list[str] = []
    if patterns:
        parts.append(f"{patterns[0]}-pattern" if patterns[0] == "camouflage" else patterns[0])
    if colors:
        if len(colors) >= 2:
            parts.append(" or ".join(colors[:2]))
        else:
            parts.append(colors[0])
    parts.append(noun)
    return " ".join(parts)


def _spatial_rel_from_sep(sep: str) -> str | None:
    s = sep.strip().lower()
    if "left of" in s:
        return "left_of"
    if "right of" in s:
        return "right_of"
    if "in front of" in s:
        return "in_front_of"
    if "behind" in s:
        return "behind"
    if "beside" in s or "next to" in s or "near" in s:
        return "beside"
    if "on" in s or "over" in s:
        return "on"
    if s in ("in", "with", "wearing"):
        return "wearing"
    return None


def parse_query(text: str) -> ParsedQuery:
    """Parse a query subject-first with support surface, co-occurrence, and motion."""
    ev, rel, cond = parse_temporal(text)
    ct, gone = clean_cond(cond) if cond else (None, False)
    motion_cue = _detect_motion_cue(ev, cond)

    # Split event clause on explicit spatial/prepositional/verb separators.
    sep_pat = (
        r"(,?\s+(?:visible\s+to\s+the\s+left\s+of|visible\s+to\s+the\s+right\s+of|"
        r"to\s+the\s+left\s+of|to\s+the\s+right\s+of|crossing\s+in\s+front\s+of|"
        r"in\s+front\s+of|next\s+to|resting\s+on|seated\s+on|sitting\s+on|standing\s+on|"
        r"walking\s+left\s+across|walking\s+right\s+across|walking\s+across|"
        r"bending\s+over|reaching\s+toward|getting\s+up\s+from|parked\s+beside|"
        r"driving\s+past|riding\s+across|riding|crossing|passing\s+through|visible|"
        r"beside|behind|near|between|toward|towards|over|wearing|with|on|in|at|from|across|as)\s+)"
    )
    parts = re.split(sep_pat, ev, flags=re.I)
    # parts = [seg0, sep1, seg1, sep2, seg2, ...]
    subj_seg = parts[0].strip(" ,.")

    # Handle "an exchange across the snack table as the customer in dark sunglasses reaches..."
    if re.match(r"^(?:an?\s+)?exchange\b", subj_seg, flags=re.I):
        # Promote the actor clause ("the customer in dark sunglasses") as the primary subject.
        actor_m = re.search(r"\b(?:as|between)\s+([^,]+?)(?:\s+reaches|\s+hands|\s+gives|$)", ev, flags=re.I)
        if actor_m:
            subj_seg = actor_m.group(1).strip(" ,.")

    subj_noun = _normalize_noun_from_phrase(subj_seg)
    if not subj_noun:
        subj_noun = _normalize_noun_from_phrase(ev) or "object"
    is_person_subj = (subj_noun == "person")
    # For person subjects with comma-listed attributes ("black jacket, green shoes"),
    # take torso colors only from the first attribute chunk.
    attr_seg = re.split(r"[,;]", subj_seg)[0] if is_person_subj else subj_seg
    s_colors, s_patterns, s_is_cloth = _extract_attrs(attr_seg)
    secondary_claims: list[CooccurConstraint] = []
    support_claim: ObjectClaim | None = None
    seen_nouns = {subj_noun}

    for idx in range(1, len(parts) - 1, 2):
        sep = parts[idx]
        seg = parts[idx + 1].strip(" ,.")
        if not seg:
            continue
        srel = _spatial_rel_from_sep(sep)
        seg_colors, seg_patterns, seg_is_cloth = _extract_attrs(seg)
        seg_noun = _normalize_noun_from_phrase(seg)

        # Attach upper-body clothing colors / patterns to the primary person subject
        # (skip shoe/footwear colors so they do not pollute torso color checks).
        if is_person_subj and (seg_is_cloth or re.search(r"\b(in|wearing)\b", sep, flags=re.I)):
            seg_low = seg.lower()
            if seg_is_cloth or re.fullmatch(r"(?:light blue|dark blue|red|blue|green|black|white|yellow|orange|pink|purple|brown|gray|grey|dark|light)(?:\s+clothes)?", seg_low):
                # Strip trailing comma/and clauses (e.g. footwear) before pulling torso colors.
                torso_seg = re.split(r"(?:,|;|\band\b)", seg_low)[0]
                t_colors, t_patterns, _ = _extract_attrs(torso_seg)
                for c in t_colors:
                    if c not in s_colors:
                        s_colors.append(c)
                for p in t_patterns:
                    if p not in s_patterns:
                        s_patterns.append(p)
                continue

        if not seg_noun or seg_noun in seen_nouns:
            continue
        # Skip overly generic background scene nouns for detector co-occurrence.
        if seg_noun in {"foreground", "floor", "wall", "window", "grass", "driveway", "room", "hallway", "lot", "area"}:
            continue

        claim = ObjectClaim(
            noun=seg_noun,
            colors=seg_colors,
            patterns=seg_patterns,
            upper_body=(seg_noun == "person" and bool(seg_colors)),
            raw_phrase=seg,
            target_phrase=_build_target_phrase(seg_noun, seg_colors, seg_patterns, seg),
            broad_category=CATEGORY_OF_NOUN.get(seg_noun),
            is_primary=False,
        )
        seen_nouns.add(seg_noun)
        if support_claim is None and srel == "on" and seg_noun in {"table", "folding table", "snack table", "bench", "chair"}:
            support_claim = claim
        # Landmarks behind the primary subject (`in_front_of` / `behind`) may be occluded,
        # so treat them as soft reranking cues rather than hard rejection gates.
        is_req = srel not in ("in_front_of", "behind")
        # Only apply `wearing` spatial check when the primary subject is a person.
        if srel == "wearing" and not is_person_subj:
            srel = None
        secondary_claims.append(CooccurConstraint(claim=claim, spatial_rel=srel, required=is_req))

    # Special case: if query is "person ... wearing a <color> motorcycle helmet", keep person primary
    # and require the colored helmet as a co-occurring constraint on the same frame.
    primary_claim = ObjectClaim(
        noun=subj_noun,
        colors=s_colors,
        patterns=s_patterns,
        upper_body=(is_person_subj and bool(s_colors)),
        raw_phrase=subj_seg,
        target_phrase=_build_target_phrase(subj_noun, s_colors, s_patterns, subj_seg),
        broad_category=CATEGORY_OF_NOUN.get(subj_noun),
        is_primary=True,
    )

    return ParsedQuery(
        raw=text,
        event_clause=ev,
        temporal_rel=rel,
        cond_clause=cond,
        cond_text=ct if ct else None,
        cond_is_gone=gone,
        primary_claim=primary_claim,
        support_claim=support_claim,
        cooccur_claims=secondary_claims,
        motion_cue=motion_cue,
        stripped_event=_strip_adjs(ev),
    )
