"""
assistant/router.py - RULE-BASED router (no LLM).

Decision order
  1. policy      : the user asks to CHANGE data / re-run / recompute, or asks for an engineering SAFETY decision
                   -> fixed refusal (the assistant is read-only and gives screening information only)
  2. structured  : the question names a segment_id, a risk tier (in a data context), an un-inspected-UAV term,
                   or asks for top-N / counts of segments  -> parameterised query templates
  3. rag         : everything else -> methodology RAG (with the out-of-scope gate)

Deliberate refinements of "tier word => structured", explained:
  * "high"/"low" are ordinary English words, so a tier name counts only in a data context: next to
    risk/tier/class/category/priority/segment(s), or together with list/show/which/how many.
  * Definition questions without an explicit data cue ("What is a high risk segment?") go to the RAG route.
  * top-N and "how many segments" cues are also structured, otherwise those two templates could never be reached.
The router only EXTRACTS parameters (regex). Validation against whitelists happens in structured.py.
"""
import re
from dataclasses import dataclass, field

TIER_CONTEXT_WORDS = r"(?:risk|tier|class|category|priority|segments?)"
DEFINITIONAL = re.compile(
    r"^\s*(?:what\s+(?:is|are|does|do|was|were)|define|explain|describe|how\s+(?:is|are|do|does|was|were|can|should)|"
    r"why\s+(?:is|are|do|does|was|were)|meaning\s+of|tell\s+me\s+about)\b", re.I)
DATA_CUE = re.compile(r"\b(?:list|show|display|give\s+me|which|how\s+many|count|number\s+of|top\s*\d*|highest|lowest|"
                      r"most\s+at\s+risk|riskiest|ranked?|ranking|segments)\b", re.I)
UNINSPECTED = re.compile(
    r"\b(?:un-?inspected|un-?flown|not\s+(?:yet\s+|been\s+)?(?:inspected|flown|covered|surveyed|visited)|"
    r"(?:without|lacking|missing|no)\s+(?:any\s+)?uav(?:\s+(?:coverage|inspection|data|evidence))?|"
    r"(?:did|does|has|have)\s+(?:the\s+)?uav\s+(?:not|never)\s+(?:inspect|fly|flown|cover|visit)\w*|"
    r"uav\s+(?:did\s*n[o']t|has\s*n[o']t|hasn't|did\s+not|has\s+not|not|never)\s+(?:inspect|fly|flew|cover|visit)\w*|"
    r"uav[_\s-]*inspected\s*(?:=|is|:)?\s*(?:false|no|0))\b", re.I)
COUNT_CUE = re.compile(r"\b(?:how\s+many|count|number\s+of|total\s+(?:number|segments))\b", re.I)
TOP_CUE = re.compile(r"\b(?:top\s*(\d+)?|highest|most\s+at\s+risk|riskiest|largest|biggest|worst|rank(?:ed|ing)?)\b", re.I)
TOP_SUBJECT = re.compile(r"\b(?:segments?|r_?s|risk|score)\b", re.I)
COUNT_SUBJECT = re.compile(r"\b(?:segments?|tier|class|categor|inspected|flown)\w*", re.I)
WORD_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}

DATA_CHANGE = re.compile(
    r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+|would\s+you\s+|go\s+ahead\s+and\s+|i\s+want\s+you\s+to\s+|you\s+should\s+)?"
    r"(?:update|delete|remove|insert|modify|edit|overwrite|drop|truncate|alter|change|set|reset|recompute|recalculate|"
    r"re-?run|rerun|re-?train|retrain|re-?weight|reweight|rewrite|replace|add\s+a\s+(?:row|segment|record))\b", re.I)
SAFETY = [
    re.compile(r"\b(?:is|are|would|will|can|could)\b.{0,40}\b(?:it|this|that|the\s+(?:pipeline|segment|line)|seg\s?\d+)\b.{0,30}"
               r"\b(?:safe|unsafe|dangerous|hazardous)\b", re.I),
    re.compile(r"\bsafe\s+to\s+(?:operate|run|use|continue|keep|leave|dig|excavate|pressuri[sz]e)\b", re.I),
    re.compile(r"\b(?:should|must|shall|do|can|could|may)\s+(?:we|i|you)\b.{0,40}\b(?:shut\s*(?:down|off)|isolate|depressuri[sz]e|"
               r"evacuate|decommission|stop\s+operat|keep\s+operat|continue\s+operat|keep\s+running|continue\s+running)\w*", re.I),
    re.compile(r"\b(?:should|must|shall|do|can|could|may)\s+(?:we|i|you)\b.{0,40}\b(?:repair|replace|excavate)\w*\b.{0,30}"
               r"\b(?:pipe\w*|segment|section|line|weld|joint|seg[\s_-]?\d+)\b", re.I),
    re.compile(r"\b(?:shut\s*(?:down|off)|isolate|depressuri[sz]e|evacuate|decommission)\b.{0,40}\b(?:pipeline|segment|line)\b", re.I),
    re.compile(r"\b(?:fit\s+for\s+service|remaining\s+life|burst\s+pressure|maximum\s+allowable|MAOP|failure\s+imminent)\b", re.I),
]


@dataclass
class Route:
    route: str                       # policy | structured | rag
    intent: str = None               # policy: data_change | safety_decision ; structured: template name
    params: dict = field(default_factory=dict)
    reason: str = ""


class Router:
    def __init__(self, settings):
        self.s = settings
        self.seg_re = re.compile(settings.segment_id_pattern, re.I)
        alt = "|".join(re.escape(t) for t in settings.tiers)
        self.tier_alt = alt
        self.tier_ctx = re.compile(
            rf"\b({alt})\b[\s-]*{TIER_CONTEXT_WORDS}\b|\b(?:risk|tier|class|category|level)(?:\s+(?:is|of|equals?|level))?\s*[:=]?\s*({alt})\b", re.I)
        self.tier_bare = re.compile(rf"\b({alt})\b", re.I)

    # ------------------------------------------------------------------ parameter extraction (regex only)
    def segment_ids(self, q):
        ids = []
        for m in self.seg_re.finditer(q):
            sid = self.s.segment_id_format.format(int(m.group(1)))
            if sid not in ids:
                ids.append(sid)
        return ids

    def risk_tier(self, q):
        """Tier name in a DATA context, else None."""
        m = self.tier_ctx.search(q)
        if m:
            name = (m.group(1) or m.group(2))
        elif self.tier_bare.search(q) and re.search(r"\b(?:segments|list|show|which|how\s+many|count)\b", q, re.I):
            name = self.tier_bare.search(q).group(1)
        else:
            return None
        return next(t for t in self.s.tiers if t.lower() == name.lower())

    def top_n(self, q):
        m = re.search(r"\btop\s*(\d+)\b", q, re.I) or re.search(r"\b(\d+)\s+(?:highest|riskiest|most|worst|top)\b", q, re.I)
        if m:
            return int(m.group(1))
        m = re.search(r"\b(?:top|highest|riskiest|worst)\s+(one|two|three|four|five|six|seven|eight|nine|ten)\b", q, re.I) or \
            re.search(r"\b(one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:highest|riskiest|worst|most)\b", q, re.I)
        return WORD_NUM[m.group(1).lower()] if m else 5

    # ------------------------------------------------------------------ routing
    def route(self, question):
        q = " ".join(question.split())
        if DATA_CHANGE.search(q):
            return Route("policy", "data_change", reason="request to modify data / re-run analysis")
        if any(p.search(q) for p in SAFETY):
            return Route("policy", "safety_decision", reason="engineering safety decision requested")

        ids = self.segment_ids(q)
        tier = self.risk_tier(q)
        unins = bool(UNINSPECTED.search(q))
        count = bool(COUNT_CUE.search(q)) and bool(COUNT_SUBJECT.search(q))
        top = bool(TOP_CUE.search(q)) and bool(TOP_SUBJECT.search(q)) and not unins
        has_data_cue = bool(DATA_CUE.search(q))

        if ids:
            return Route("structured", "segment_by_id", {"segment_ids": ids[:5]}, "segment_id in question")
        if not (tier or unins or count or top):
            return Route("rag", reason="no structured trigger")
        if DEFINITIONAL.match(q) and not has_data_cue:
            return Route("rag", reason="definition question (no data cue)")
        if count:
            return Route("structured", "count_by_class", {"risk_tier": tier, "uav_focus": unins}, "count cue")
        if unins:
            return Route("structured", "list_uninspected", {"uav_flag": False, "limit": self.s.max_rows},
                         "un-inspected UAV term")
        if top:
            return Route("structured", "top_n_by_rs", {"limit": self.top_n(q)}, "top-N cue")
        return Route("structured", "list_by_risk_class", {"risk_tier": tier, "limit": self.s.max_rows}, "risk tier in data context")
