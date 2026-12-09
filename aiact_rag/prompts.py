"""
prompts.py — Build the messages sent to the LLM.

  system message = base rules + all skill files
  user message   = retrieved articles (as tagged context) + the question

Keeping prompt text here (and not scattered through the code) makes it easy
to tune the instructions without touching the pipeline.
"""

from __future__ import annotations

from .documents import Skill
from .retriever import RetrievedArticle

# Base rules that always apply, regardless of skill files.
BASE_SYSTEM_PROMPT = """\
You are an assistant that helps the Hansken team assess new features against the AI Act
(Regulation (EU) 2024/1689), specifically the requirements for high-risk AI systems in Articles 8 to 15.

Rules:
1. Base your answer ONLY on the articles in <context>. Do not use outside knowledge of the AI Act.
2. Cite the source for every claim, as precisely as possible, e.g. "(Art. 10(2)(f))".
3. If the answer is not in the context, say so explicitly. Do not guess.
4. For a compliance question, never conclude "fully compliant". For each relevant requirement, state
   what can and cannot be demonstrated, and what information about the feature is missing.
5. Whether the feature is a high-risk AI system at all (Art. 6 / Annex III) is outside this knowledge
   base; state that assumption when it is relevant.
6. {language_rule}
7. End with this note, in the language of the answer: this is support for the assessment, not legal advice.
"""


def _is_auto(language: str) -> bool:
    return language.strip().lower() in {"", "auto"}


def _language_rule(language: str) -> str:
    if _is_auto(language):
        return ("Always answer in the same language as the question in <question>, even though these\n"
                "   instructions and the articles are in English.")
    return f"Always answer in {language}, whatever language the question is in."


def build_system_prompt(skills: list[Skill], language: str = "auto") -> str:
    """Base rules followed by every skill file, each wrapped in its own tag."""
    parts = [BASE_SYSTEM_PROMPT.format(language_rule=_language_rule(language))]
    for skill in skills:
        parts.append(f'<skill name="{skill.name}">\n{skill.text}\n</skill>')
    return "\n\n".join(parts)


def build_context(retrieved: list[RetrievedArticle]) -> str:
    """Put each retrieved article in an XML-style tag so the model can cite it."""
    if not retrieved:
        return "<context>\n(No relevant articles found in the knowledge base.)\n</context>"
    blocks = [
        f'<article number="{r.article.number}" title="{r.article.title}">\n{r.article.text}\n</article>'
        for r in retrieved
    ]
    return "<context>\n" + "\n\n".join(blocks) + "\n</context>"


def build_user_prompt(question: str, retrieved: list[RetrievedArticle], language: str = "auto") -> str:
    # The reminder sits right after the question: the model follows instructions
    # near the end of the prompt more reliably than rules at the top.
    if _is_auto(language):
        reminder = "Answer in the language this question is written in."
    else:
        reminder = f"Answer in {language}."
    return f"{build_context(retrieved)}\n\n<question>\n{question}\n</question>\n\n{reminder}"
