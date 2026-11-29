"""
Main scoring pipeline.

Public interface:
    score_essay(grade, genre, essay_text) -> AssessmentScore
    score_student(grade, essays)          -> StudentReport

Constitution requirement: retrieval MUST occur before every LLM call.
The scorer raises ValueError immediately if validation fails, before
any retrieval or LLM call is made.

Supported LLM_PROVIDER values:
    "gemini"             — Google Gemini (default)
    "openai"             — OpenAI-compatible endpoint (Ollama, remote OSS, etc.)
    "granite"            — IBM Granite direct via ibm-watsonx-ai SDK
                           Requires WATSONX_APIKEY, WATSONX_PROJECT_ID,
                           WATSONX_URL, WATSONX_MODEL_ID.
    "watsonx_orchestrate"— IBM watsonx Orchestrate agent backed by Granite LLM
                           Requires WXO_SERVICE_URL, WXO_API_TOKEN, WXO_AGENT_ID.
"""
import json
import logging
import os
import re

from dotenv import load_dotenv

from src.models.result import AssessmentScore, CriterionScore, StudentReport
from src.retrieval.retriever import retrieve_rubric_chunks
from src.scoring.prompt import build_scoring_prompt, get_standard
from src.scoring.validator import validate_inputs

load_dotenv()

logger = logging.getLogger(__name__)

_MAX_RETRIES = 2


# ── LLM factory ──────────────────────────────────────────────────────────────

def _build_llm():
    """
    Build and return the LangChain LLM from environment config.

    Supported providers (set LLM_PROVIDER env var):
      "gemini"  → ChatGoogleGenerativeAI  (default; requires GOOGLE_API_KEY)
      "openai"  → ChatOpenAI / Ollama     (requires OPENAI_API_BASE + OPENAI_API_KEY)
      "granite" → ChatWatsonx direct to IBM Granite (requires WATSONX_APIKEY,
                  WATSONX_PROJECT_ID, WATSONX_URL, WATSONX_MODEL_ID)
    """
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    model = os.getenv("LLM_MODEL", "gemini-3-flash-preview")

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        api_key = os.getenv("GOOGLE_API_KEY", "")
        if not api_key or api_key == "your-google-api-key-here":
            raise ValueError(
                "GOOGLE_API_KEY is not set. "
                "Get a free key at https://aistudio.google.com/app/apikey "
                "and add it to your .env file."
            )
        logger.info("Building Gemini LLM: model=%s", model)
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=0,
            max_output_tokens=4096,
            response_mime_type="application/json",
        )

    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        api_base = os.getenv("OPENAI_API_BASE", "http://localhost:11434/v1")
        api_key = os.getenv("OPENAI_API_KEY", "ollama")
        logger.info("Building OpenAI-compatible LLM: model=%s base=%s", model, api_base)
        return ChatOpenAI(
            model_name=model,
            openai_api_base=api_base,
            openai_api_key=api_key,
            temperature=0,
            max_tokens=2048,
        )

    elif provider == "granite":
        from langchain_ibm import ChatWatsonx
        from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams

        apikey = os.getenv("WATSONX_APIKEY", "")
        project_id = os.getenv("WATSONX_PROJECT_ID", "")
        url = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")
        model_id = os.getenv("WATSONX_MODEL_ID", "ibm/granite-4-h-small")

        missing = [
            name for name, val in [
                ("WATSONX_APIKEY", apikey),
                ("WATSONX_PROJECT_ID", project_id),
            ]
            if not val or val.startswith("your-")
        ]
        if missing:
            raise ValueError(
                f"Granite provider requires these env vars to be set: "
                f"{', '.join(missing)}. See .env.example for instructions."
            )

        logger.info("Building Granite LLM: model=%s url=%s", model_id, url)
        return ChatWatsonx(
            model_id=model_id,
            url=url,
            apikey=apikey,
            project_id=project_id,
            params={
                GenParams.DECODING_METHOD: "greedy",
                GenParams.MAX_NEW_TOKENS: 4096,
                GenParams.TEMPERATURE: 0,
            },
        )

    elif provider == "watsonx_orchestrate":
        # Sentinel value — signals score_essay() to use the WXO path instead
        # of an LLM object.  Returning None here keeps _build_llm() consistent;
        # score_essay() checks the provider before invoking.
        return None

    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER={provider!r}. "
            "Valid options: 'gemini', 'openai', 'watsonx_orchestrate'"
        )


# ── Output parser ─────────────────────────────────────────────────────────────

def _parse_llm_output(raw: str, rubric_docs: list) -> list[dict]:
    """
    Parse the LLM's raw response string into a list of criterion score dicts.

    Strips markdown code fences if present, then JSON-parses.
    Returns a list of dicts with keys: criterion_name, level, descriptor, rationale.

    Raises:
        ValueError: If the JSON cannot be parsed or is not a list.
    """
    # Gemini may return content as a list of parts — flatten to string
    if isinstance(raw, list):
        raw = " ".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in raw
        )

    # Strip markdown fences: ```json ... ``` or ``` ... ```
    cleaned = re.sub(r"```(?:json)?\s*", "", raw).strip()
    cleaned = re.sub(r"```\s*$", "", cleaned).strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM output is not valid JSON: {exc}\nRaw output:\n{raw}") from exc

    if not isinstance(data, list):
        raise ValueError(f"Expected JSON array, got {type(data).__name__}. Raw:\n{raw}")

    return data


def _dicts_to_criterion_scores(
    dicts: list[dict],
    rubric_docs: list,
) -> list:
    """Convert parsed LLM dicts to CriterionScore objects, clamping levels."""
    from src.models.result import CriterionScore
    from src.scoring.validator import clamp_level

    scores = []
    for item in dicts:
        raw_level = item.get("level", 1)
        criterion_name = item.get("criterion_name", "Unknown")
        level = clamp_level(raw_level, criterion_name)

        scores.append(CriterionScore(
            criterion_name=criterion_name,
            level=level,
            descriptor=str(item.get("descriptor", "")),
            rationale=str(item.get("rationale", "")),
        ))

    return scores


# ── Structural override ───────────────────────────────────────────────────────

_CONCLUSION_SIGNALS = (
    "in conclusion", "in summary", "to conclude", "to summarize",
    "in closing", "overall,", "finally,", "therefore,", "thus,",
    "in the end", "as shown", "as demonstrated", "it is clear",
    "this shows", "this demonstrates",
)

# Minimum fraction of the essay that must appear after the last body paragraph
# for it to be considered a concluding section (last ~20 % of the text).
_CONCLUSION_TAIL_RATIO = 0.20


def _has_conclusion(essay_text: str) -> bool:
    """
    Return True if the essay appears to contain a conclusion.

    Checks two signals:
      1. A known conclusion phrase anywhere in the text (case-insensitive).
      2. The last paragraph is structurally distinct and non-trivial
         (≥ 20 words), suggesting a wrap-up even without an explicit phrase.
    """
    lower = essay_text.lower()

    # Signal 1: explicit conclusion phrase
    if any(sig in lower for sig in _CONCLUSION_SIGNALS):
        return True

    # Signal 2: last paragraph has ≥ 20 words and starts in the last 20 % of text
    paragraphs = [p.strip() for p in essay_text.split("\n\n") if p.strip()]
    if len(paragraphs) >= 2:
        last_para = paragraphs[-1]
        tail_start = int(len(essay_text) * (1.0 - _CONCLUSION_TAIL_RATIO))
        para_pos = essay_text.rfind(last_para)
        if para_pos >= tail_start and len(last_para.split()) >= 20:
            return True

    return False


def _apply_structural_overrides(
    criteria: list,
    essay_text: str,
    genre: str,
) -> list:
    """
    Deterministically enforce Level 1 for absent structural elements.

    Currently handles: Conclusion criterion (informative genre).
    When the essay has no detectable conclusion and the LLM returned a score
    above 1 for a 'Conclusion' criterion, the score is forced to Level 1 and
    the rationale is replaced with a clear statement of absence.
    """
    from src.models.result import CriterionScore

    if _has_conclusion(essay_text):
        return criteria

    corrected = []
    for cs in criteria:
        if cs.criterion_name.lower() == "conclusion" and cs.level > 1:
            logger.warning(
                "Structural override: Conclusion criterion scored %d by LLM "
                "but no conclusion detected in essay — forcing Level 1.",
                cs.level,
            )
            cs = CriterionScore(
                criterion_name=cs.criterion_name,
                level=1,
                descriptor="Conclusion is missing or unrelated to the topic",
                rationale=(
                    "The essay ends abruptly with no concluding paragraph, "
                    "summary statement, or closing signal phrase."
                ),
            )
        corrected.append(cs)
    return corrected


# ── Core scorer ───────────────────────────────────────────────────────────────

def score_essay(
    grade: int,
    genre: str,
    essay_text: str,
    llm=None,
) -> "AssessmentScore":  # noqa: F821
    """
    Score a single student essay against the matching CCSS rubric.

    Args:
        grade:      Student grade level (6, 7, or 8).
        genre:      Writing genre — "argumentative", "informative", or "narrative".
        essay_text: The student's essay as a plain-text string.
        llm:        Optional pre-built LLM (for testing); built from env vars if None.

    Returns:
        AssessmentScore with six CriterionScores, total, and performance level.

    Raises:
        ValueError:       If input validation fails (bad grade, genre, or empty text).
        FileNotFoundError: If the vector store for the given grade is not ingested.
        RuntimeError:     If the LLM fails to return valid JSON after max retries.
    """
    # 1. Validate inputs — fail fast before any expensive operations
    errors = validate_inputs(grade, genre, essay_text)
    if errors:
        messages = "; ".join(f"[{e.field}] {e.message}" for e in errors)
        raise ValueError(f"Input validation failed: {messages}")

    # 2. Retrieve rubric chunks (constitution: MUST happen before LLM call)
    logger.info("Retrieving rubric chunks: grade=%d genre=%s", grade, genre)
    rubric_docs = retrieve_rubric_chunks(grade=grade, genre=genre)
    if not rubric_docs:
        raise RuntimeError(
            f"No rubric chunks retrieved for grade={grade} genre={genre}. "
            "Re-run ingestion: python -m src.ingestion.ingest"
        )

    standard = get_standard(grade, genre)

    # 3. Build prompt
    messages = build_scoring_prompt(
        grade=grade,
        genre=genre,
        standard=standard,
        rubric_docs=rubric_docs,
        essay_text=essay_text,
    )

    # 4. Invoke LLM (or WXO agent) with retry on bad JSON
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()

    # Determine whether to use the watsonx Orchestrate path.
    # llm=None AND provider=="watsonx_orchestrate" → WXO path.
    # llm=None AND any other provider            → build LangChain LLM.
    # llm supplied by caller                     → use it directly (test/override).
    _use_wxo = (llm is None) and (provider == "watsonx_orchestrate")

    if llm is None and not _use_wxo:
        llm = _build_llm()

    raw_output = ""
    last_error: Exception | None = None
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            logger.info("Invoking %s (attempt %d/%d)",
                        "WXO agent" if _use_wxo else "LLM", attempt, _MAX_RETRIES)

            if _use_wxo:
                from src.scoring.wxo_scorer import call_wxo_agent
                from langchain_core.messages import SystemMessage, HumanMessage
                # Extract system and user content from the pre-built message list
                system_content = next(
                    (m.content for m in messages if isinstance(m, SystemMessage)), ""
                )
                user_content = next(
                    (m.content for m in messages if isinstance(m, HumanMessage)), ""
                )
                raw_output = call_wxo_agent(system_content, user_content)
            else:
                response = llm.invoke(messages)
                raw_output = response.content

            criterion_dicts = _parse_llm_output(raw_output, rubric_docs)
            break
        except (ValueError, AttributeError) as exc:
            last_error = exc
            logger.warning("Parse attempt %d failed: %s", attempt, exc)
            if attempt == _MAX_RETRIES:
                raise RuntimeError(
                    f"Scorer failed to return valid JSON after {_MAX_RETRIES} attempts. "
                    f"Last error: {last_error}\nLast output:\n{raw_output}"
                ) from last_error

    # 5. Convert to CriterionScore objects, clamp levels
    criteria = _dicts_to_criterion_scores(criterion_dicts, rubric_docs)

    # 5b. Deterministic structural overrides (e.g. missing conclusion)
    criteria = _apply_structural_overrides(criteria, essay_text, genre)

    # 6. Build AssessmentScore and compute total + level
    assessment = AssessmentScore(
        grade=grade,
        genre=genre,
        standard=standard,
        criteria=criteria,
    )
    assessment.compute_total_and_level()

    logger.info(
        "Scored grade=%d genre=%s total=%d level=%s",
        grade, genre, assessment.total, assessment.performance_level,
    )
    return assessment


def score_student(
    grade: int,
    essays: dict[str, str],
    llm=None,
) -> "StudentReport":  # noqa: F821
    """
    Score all three genre essays for one student and return an aggregate report.

    Args:
        grade:  Student grade level (6, 7, or 8).
        essays: Dict mapping genre → essay_text.
                e.g. {"argumentative": "...", "informative": "...", "narrative": "..."}
        llm:    Optional pre-built LLM (for testing).

    Returns:
        StudentReport with three AssessmentScores and aggregate total/level.
    """
    if llm is None:
        llm = _build_llm()

    assessments = []
    for genre, text in essays.items():
        logger.info("Scoring genre=%s for grade=%d", genre, grade)
        assessment = score_essay(grade=grade, genre=genre, essay_text=text, llm=llm)
        assessments.append(assessment)

    report = StudentReport(grade=grade, assessments=assessments)
    report.compute_aggregate()
    return report
