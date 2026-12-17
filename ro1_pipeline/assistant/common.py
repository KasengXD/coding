"""assistant/common.py - tiny helpers shared by the routes."""
SIM_MARK = "[Simulated]"


def apply_simulated_tag(text, simulated):
    """Rule: if ANY record/excerpt behind the answer is synthetic, the answer ENDS with '[Simulated]'."""
    text = text.rstrip()
    if simulated and not text.endswith(SIM_MARK):
        text += " " + SIM_MARK
    return text


def cite_ids(ids, max_show=12):
    ids = list(dict.fromkeys(ids))
    shown = ", ".join(ids[:max_show])
    return f"[{shown}{f', +{len(ids) - max_show} more' if len(ids) > max_show else ''}]"
