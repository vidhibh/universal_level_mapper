import numpy as np
import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from hierarchy.reference import LEVEL_HIERARCHY
from hierarchy.leveling_standard import (
    FAMILY_RUBRIC,
    FUNCTION_VARIANTS,
    REGION_VARIANTS,
    boundary_for_level,
    family_for_level,
)

# Load embedding model (alias + semantic understanding)
model = SentenceTransformer("all-MiniLM-L6-v2")

# Flatten reference titles
reference_titles = []
reference_levels = []

for level, titles in LEVEL_HIERARCHY.items():
    for t in titles:
        reference_titles.append(t)
        reference_levels.append(level)

# Precompute embeddings
reference_embeddings = model.encode(reference_titles)

# Seniority keywords for reasoning
SENIORITY_KEYWORDS = [
    "intern","junior","associate","senior","lead","staff",
    "principal","architect","manager","director","head",
    "vp","vice president","cto","chief"
]

MANAGER_KEYWORDS = {"manager", "mgr"}
EXECUTIVE_KEYWORDS = {"director", "head", "vp", "vice president", "chief", "cto"}
IC_KEYWORDS = {
    "engineer",
    "developer",
    "scientist",
    "analyst",
    "architect",
    "specialist",
    "researcher",
    "accountant",
    "recruiter",
    "hr",
    "human resources",
    "marketing",
    "sales",
    "operations",
    "finance",
    "consultant",
    "counsel",
    "coordinator",
    "associate",
    "executive",
}

LEVEL_ORDER = [f"L{i}" for i in range(10)]
LEVEL_TO_INDEX = {lvl: idx for idx, lvl in enumerate(LEVEL_ORDER)}

EXACT_LEVEL_HINTS = [
    ("assistant dean", 8),
    ("deputy", 8),
    ("associate general counsel", 8),
    ("deputy general counsel", 8),
    ("research fellow", 6),
    ("principal", 6),
    ("staff", 5),
    ("lead", 5),
    ("assistant professor", 5),
    ("associate professor", 6),
    ("professor", 8),
    ("dean", 9),
    ("superintendent", 9),
    ("manager ii", 7),
    ("senior manager", 7),
    ("general manager", 7),
    ("regional manager", 7),
    ("country manager", 7),
    ("site lead", 7),
    ("director", 8),
    ("head of", 8),
    ("vice president", 9),
    (" vp ", 9),
    ("chief", 9),
    ("cxo", 9),
    ("senior", 4),
    ("associate", 2),
    ("junior", 1),
    ("entry level", 1),
    ("intern", 0),
    ("apprentice", 0),
    ("trainee", 0),
]


def normalize_title(text: str) -> str:
    cleaned = text.lower()
    cleaned = cleaned.replace("ml ops", "mlops")
    cleaned = cleaned.replace("sre", "site reliability engineer")
    cleaned = cleaned.replace("postdoc", "postdoctoral")
    cleaned = re.sub(r"\bcio\b", "chief information officer", cleaned)
    cleaned = re.sub(r"\bcto\b", "chief technology officer", cleaned)
    cleaned = re.sub(r"\bcfo\b", "chief financial officer", cleaned)
    cleaned = re.sub(r"\bchro\b", "chief human resources officer", cleaned)
    cleaned = re.sub(r"\bcmo\b", "chief marketing officer", cleaned)
    cleaned = re.sub(r"\bcoo\b", "chief operating officer", cleaned)
    cleaned = re.sub(r"\bcpo\b", "chief product officer", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


reference_titles_normalized = {normalize_title(t) for t in reference_titles}


def has_any_phrase(text: str, phrases) -> bool:
    return any(p in text for p in phrases)


def infer_track(title_norm: str) -> tuple[str, float]:
    if "chief of staff" in title_norm:
        return "Manager", 0.8
    if has_any_phrase(title_norm, {"chief", "vice president", " vp ", "ceo", "dean", "superintendent"}):
        return "Executive", 0.9
    if has_any_phrase(title_norm, {"director", "head of", "manager", "site lead", "country manager"}):
        return "Manager", 0.8
    return "IC", 0.7


def infer_level_prior(title_norm: str) -> tuple[int | None, float]:
    for phrase, lvl in EXACT_LEVEL_HINTS:
        if phrase in title_norm:
            # stronger hints for upper-level explicit markers
            strength = 1.0 if phrase in {"chief", "vice president", "director", "head of", "dean", "superintendent"} else 0.8
            return lvl, strength

    # Universal fallback heuristics for unseen titles.
    if "manager" in title_norm:
        return 5, 0.75
    if "analyst" in title_norm:
        return 3, 0.70
    if "engineer" in title_norm:
        return 3, 0.70
    if "specialist" in title_norm:
        return 3, 0.70
    if "coordinator" in title_norm or "administrator" in title_norm:
        return 2, 0.65
    if "auditor" in title_norm:
        return 3, 0.70
    if "consultant" in title_norm:
        return 3, 0.70
    if "counselor" in title_norm:
        return 3, 0.70

    return None, 0.0


def role_penalty(input_title: str, candidate_title: str) -> float:
    """Penalty/boost to avoid cross-track mistakes such as IC -> Manager."""
    input_norm = normalize_title(input_title)
    cand_norm = normalize_title(candidate_title)

    input_is_manager = has_any_phrase(input_norm, MANAGER_KEYWORDS)
    input_is_exec = has_any_phrase(input_norm, EXECUTIVE_KEYWORDS)
    input_is_ic = has_any_phrase(input_norm, IC_KEYWORDS)
    input_is_head = "head of" in input_norm
    input_is_chief = "chief" in input_norm
    input_is_vp = "vp" in input_norm or "vice president" in input_norm
    input_is_deputy = "deputy" in input_norm
    input_is_associate = "associate" in input_norm

    # "Chief of Staff" is typically a leadership staff role, not C-suite executive track.
    if "chief of staff" in input_norm:
        input_is_manager = True
        input_is_exec = False

    cand_is_manager = has_any_phrase(cand_norm, MANAGER_KEYWORDS)
    cand_is_exec = has_any_phrase(cand_norm, EXECUTIVE_KEYWORDS)
    cand_is_head = "head of" in cand_norm
    cand_is_chief = "chief" in cand_norm
    cand_is_vp = "vp" in cand_norm or "vice president" in cand_norm

    penalty = 0.0

    # If input lacks manager markers, manager candidates should not dominate.
    if cand_is_manager and not input_is_manager and not input_is_exec:
        penalty -= 0.18

    # Executive candidates require explicit executive markers.
    if cand_is_exec and not input_is_exec:
        penalty -= 0.25

    # If input clearly shows manager/executive intent, reward matching track.
    if input_is_manager and cand_is_manager:
        penalty += 0.08
    if input_is_exec and cand_is_exec:
        penalty += 0.12

    # Clear IC input should prefer non-manager/non-exec titles.
    if input_is_ic and not input_is_manager and not input_is_exec and (cand_is_manager or cand_is_exec):
        penalty -= 0.12

    # "Head of X" should not be forced to C-suite/VP unless input says chief/vp.
    if input_is_head and (cand_is_chief or cand_is_vp):
        penalty -= 0.18
    if input_is_head and cand_is_head:
        penalty += 0.10

    # Deputy/Associate executive titles should not map to the top-most executive title directly.
    if (input_is_deputy or input_is_associate) and ("general counsel" in input_norm or "cio" in input_norm):
        if "chief" in cand_norm or "general counsel" == cand_norm:
            penalty -= 0.16

    # Seniority cue mismatch penalties to avoid over-leveling.
    if "principal" in cand_norm and "principal" not in input_norm:
        penalty -= 0.14
    if "staff" in cand_norm and "staff" not in input_norm:
        penalty -= 0.10
    if "senior" in cand_norm and "senior" not in input_norm:
        penalty -= 0.06
    if "fellow" in cand_norm and "fellow" not in input_norm:
        penalty -= 0.18
    if "distinguished" in cand_norm and "distinguished" not in input_norm:
        penalty -= 0.18
    if "head of" in cand_norm and "head" not in input_norm:
        penalty -= 0.12

    # Promote clearly matching specialist phrases.
    if "site reliability engineer" in input_norm and "site reliability engineer" in cand_norm:
        penalty += 0.20
    if "devops engineer" in input_norm and "devops engineer" in cand_norm:
        penalty += 0.20
    if "platform engineer" in input_norm and "platform engineer" in cand_norm:
        penalty += 0.20
    if "scrum master" in input_norm and "scrum master" in cand_norm:
        penalty += 0.20
    if "agile coach" in input_norm and "agile coach" in cand_norm:
        penalty += 0.20
    if "general counsel" in input_norm and "general counsel" in cand_norm:
        penalty += 0.25
    if "chief of staff" in input_norm and "chief of staff" in cand_norm:
        penalty += 0.25

    return penalty


def adjust_scores(title: str, base_scores: np.ndarray) -> np.ndarray:
    adjusted = base_scores.copy()
    title_norm = normalize_title(title)
    inferred_track, track_strength = infer_track(title_norm)
    preferred_level, level_strength = infer_level_prior(title_norm)

    for idx, candidate in enumerate(reference_titles):
        cand_norm = normalize_title(candidate)
        score = adjusted[idx] + role_penalty(title, candidate)
        cand_level = reference_levels[idx]
        cand_level_idx = LEVEL_TO_INDEX[cand_level]
        cand_family = family_for_level(cand_level)

        # Track-level consistency for unseen titles.
        if inferred_track == "IC" and cand_family != "IC":
            score -= 0.14 * track_strength
        elif inferred_track == "Manager" and cand_family == "IC":
            score -= 0.12 * track_strength
        elif inferred_track == "Executive" and cand_family != "Executive":
            score -= 0.22 * track_strength

        # Penalize distance from inferred seniority level.
        if preferred_level is not None:
            level_distance = abs(cand_level_idx - preferred_level)
            score -= (0.055 * level_strength) * level_distance

        # Strong deterministic boost for exact alias hit.
        if title_norm == cand_norm:
            score += 0.35
        # Mild boost for near exact phrase containment.
        elif title_norm in cand_norm or cand_norm in title_norm:
            score += 0.08
        adjusted[idx] = score
    return adjusted

def detect_signals(title: str):
    title_l = title.lower()
    return [k for k in SENIORITY_KEYWORDS if k in title_l]

def explain_prediction(title, matched_title, level, signals, confidence, family, boundary_text):
    return f"""
Title Analyzed: {title}

Closest Known Alias Match: {matched_title}

Predicted Family: {family}

Detected Seniority Signals:
{signals if signals else "None strongly detected"}

Hierarchy Reasoning:
The system semantically matched the input title with the reference title
"{matched_title}", which belongs to hierarchy level {level}.

This placement is supported by detected seniority indicators:
{signals if signals else "No strong seniority keywords were found, relying mainly on semantic similarity."}

Confidence Justification:
Semantic similarity between the input title and the known hierarchy
reference titles produced a confidence score of {confidence:.2f}.
This reflects how strongly the title aligns with common IT industry
leveling standards.

Hard Adjacent-Level Boundaries:
{boundary_text}
""".strip()

def predict(title: str, function_name: str = "engineering", region: str = "GLOBAL"):
    emb = model.encode([title])
    sims = cosine_similarity(emb, reference_embeddings)[0]
    adjusted_sims = adjust_scores(title, sims)

    best_idx = int(np.argmax(adjusted_sims))
    confidence = float(np.clip(adjusted_sims[best_idx], 0.0, 1.0))
    level = reference_levels[best_idx]
    matched_title = reference_titles[best_idx]
    family = family_for_level(level)
    boundary_text = boundary_for_level(level)

    signals = detect_signals(title)
    explanation = explain_prediction(
        title, matched_title, level, signals, confidence, family, boundary_text
    )

    fn_key = function_name.lower()
    region_key = region.upper()
    function_variant = FUNCTION_VARIANTS.get(fn_key, FUNCTION_VARIANTS["engineering"])
    region_variant = REGION_VARIANTS.get(region_key, REGION_VARIANTS["GLOBAL"])
    family_rubric = FAMILY_RUBRIC.get(family, FAMILY_RUBRIC["IC"])
    normalized_input = normalize_title(title)
    raw_best_similarity = float(np.max(sims))
    exact_known_title = normalized_input in reference_titles_normalized
    is_low_conf = confidence < 0.60
    is_new_title = (not exact_known_title) and raw_best_similarity < 0.70
    review_reason = []
    if is_low_conf:
        review_reason.append("low_confidence")
    if is_new_title:
        review_reason.append("new_or_unseen_title")
    review_reason_text = ",".join(review_reason) if review_reason else "none"

    return {
        "title": title,
        "predicted_level": level,
        "predicted_family": family,
        "confidence": confidence,
        "raw_similarity": raw_best_similarity,
        "exact_known_title": exact_known_title,
        "is_low_conf": is_low_conf,
        "is_new_title": is_new_title,
        "review_reason": review_reason_text,
        "alias_match": matched_title,
        "seniority_signals": signals,
        "family_rubric": family_rubric,
        "function_variant": function_variant,
        "region_variant": region_variant,
        "boundary_text": boundary_text,
        "explanation": explanation,
    }
