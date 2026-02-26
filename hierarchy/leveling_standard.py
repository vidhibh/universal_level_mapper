"""Enterprise leveling standard used by the predictor.

This module defines:
1) Family-level rubric dimensions.
2) Function/region variants.
3) Hard adjacent-level boundaries.
"""

LEVEL_FAMILY_MAP = {
    "L0": "IC",
    "L1": "IC",
    "L2": "IC",
    "L3": "IC",
    "L4": "IC",
    "L5": "IC",
    "L6": "IC",
    "L7": "Manager",
    "L8": "Manager",
    "L9": "Executive",
}

FAMILY_RUBRIC = {
    "IC": {
        "scope": "Owns features/components to cross-team technical domains as level rises.",
        "impact": "Improves quality, velocity, and outcomes through direct technical contribution.",
        "autonomy": "From guided execution (L0-L2) to independent strategy-level execution (L5-L6).",
        "complexity": "From well-scoped tasks to ambiguous, multi-system architecture decisions.",
        "leadership": "Technical influence from peer mentoring to org-wide technical leadership.",
    },
    "Manager": {
        "scope": "Owns team to multi-team delivery, hiring, and people strategy.",
        "impact": "Delivers business outcomes via team performance, org health, and execution quality.",
        "autonomy": "From managing one team (L7) to broader organizational ownership (L8).",
        "complexity": "Balances execution risk, staffing, roadmap conflict, and cross-functional alignment.",
        "leadership": "People leadership, performance management, succession planning, and culture shaping.",
    },
    "Executive": {
        "scope": "Owns function/company-level technology direction and strategic priorities.",
        "impact": "Shapes enterprise outcomes, long-range bets, and executive operating model.",
        "autonomy": "Operates with board/C-suite level accountability and external representation.",
        "complexity": "Handles portfolio-level tradeoffs, M&A/market shifts, and enterprise risk.",
        "leadership": "Defines leadership bench, strategy narrative, and company-wide alignment.",
    },
}

FUNCTION_VARIANTS = {
    "engineering": {
        "focus": "System design quality, delivery reliability, maintainability, platform scalability.",
        "evidence": "Architecture docs, service ownership, incident profile, delivery metrics.",
    },
    "data": {
        "focus": "Model/data quality, experimentation rigor, insight-to-impact conversion.",
        "evidence": "Model performance, experiment outcomes, data product adoption, decision impact.",
    },
    "security": {
        "focus": "Risk reduction, control effectiveness, incident readiness, security-by-design.",
        "evidence": "Risk assessments, control coverage, vulnerability trends, incident response quality.",
    },
    "product": {
        "focus": "Problem framing, prioritization quality, customer and business outcomes.",
        "evidence": "Roadmap outcomes, user metrics, adoption/retention, stakeholder alignment.",
    },
    "support": {
        "focus": "Resolution quality, operational efficiency, customer trust and stability.",
        "evidence": "SLA compliance, resolution times, escalations, customer satisfaction.",
    },
}

REGION_VARIANTS = {
    "US": {
        "expectation": "Broad ownership and high autonomy at senior levels; strong cross-functional influence.",
        "notes": "Use market-calibrated scope expectations for high-growth and matrixed organizations.",
    },
    "EU": {
        "expectation": "Clear role boundaries, compliance-aware decision making, collaborative governance.",
        "notes": "Account for stronger regulatory constraints and cross-country coordination.",
    },
    "APAC": {
        "expectation": "Execution depth with regional scaling complexity and multi-market coordination.",
        "notes": "Consider language/market diversity and hub-spoke team models.",
    },
    "GLOBAL": {
        "expectation": "Default baseline when region is unspecified.",
        "notes": "Apply family/function rubric first; calibrate locally once region is known.",
    },
}

LEVEL_BOUNDARIES = {
    "L0-L1": "L0 is learning-focused apprenticeship. L1 independently handles routine tasks with guidance.",
    "L1-L2": "L1 executes scoped tasks. L2 consistently delivers production-quality work in a defined domain.",
    "L2-L3": "L2 contributes to existing systems. L3 owns meaningful components and handles moderate ambiguity.",
    "L3-L4": "L3 is solid contributor. L4 is senior benchmark with sustained quality, mentoring, and end-to-end ownership.",
    "L4-L5": "L4 leads within team scope. L5 drives multi-person technical direction and cross-team execution.",
    "L5-L6": "L5 leads major areas. L6 sets architectural direction with organization-level technical influence.",
    "L6-L7": "L6 is top IC. L7 transitions to accountable people management and team outcomes.",
    "L7-L8": "L7 manages a team. L8 owns multi-team/org outcomes, hiring strategy, and organizational design.",
    "L8-L9": "L8 directs a function. L9 defines enterprise strategy and executive-level business impact.",
}


def family_for_level(level: str) -> str:
    return LEVEL_FAMILY_MAP.get(level, "IC")


def boundary_for_level(level: str) -> str:
    order = [f"L{i}" for i in range(10)]
    if level not in order:
        return "No adjacent-level boundary defined."
    idx = order.index(level)
    if idx == 0:
        return LEVEL_BOUNDARIES["L0-L1"]
    if idx == len(order) - 1:
        return LEVEL_BOUNDARIES["L8-L9"]
    left = f"L{idx - 1}-L{idx}"
    right = f"L{idx}-L{idx + 1}"
    return f"Lower boundary: {LEVEL_BOUNDARIES[left]} Upper boundary: {LEVEL_BOUNDARIES[right]}"
