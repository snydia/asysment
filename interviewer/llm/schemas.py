"""Closed vocabularies shared by the runtime and the reply builders."""

REPLY_KINDS = ("brief", "suggestion", "feedback", "notes", "report")

VERDICTS = ("Strong", "Mixed", "Weak", "Inconclusive")
CLAIM_STATUSES = ("verified", "contradicted", "unverifiable")
NOTE_GROUPS = ("verified", "contradicted", "unclear")
SKILL_AREAS = (
    "ownership",
    "code_quality",
    "system_design",
    "testing",
    "debugging",
    "collaboration",
    "communication",
    "job_fit",
)
LEVELS = ("strong", "mixed", "weak")

MAX_TEXT = 400
MAX_SUMMARY = 600
MAX_QUESTION = 300
MAX_REASON = 240

_CLAIM = {
    "type": "object",
    "additionalProperties": False,
    "required": ["text", "status"],
    "properties": {
        "text": {"type": "string", "maxLength": MAX_TEXT},
        "status": {"enum": list(CLAIM_STATUSES)},
        "kind": {"enum": ["technology", "scale", "ownership", "test_coverage", "role"]},
    },
}
_REQUIREMENT = {
    "type": "object",
    "additionalProperties": False,
    "required": ["text", "priority", "type"],
    "properties": {
        "text": {"type": "string", "maxLength": MAX_TEXT},
        "priority": {"enum": ["must", "nice"]},
        "type": {
            "enum": [
                "programming",
                "testing",
                "design",
                "version_control",
                "data_storage",
                "http_api",
                "collaboration",
                "language",
                "other",
            ]
        },
    },
}
_QUESTION = {
    "type": "object",
    "additionalProperties": False,
    "required": ["question", "target_project", "area"],
    "properties": {
        "question": {"type": "string", "maxLength": MAX_QUESTION},
        "target_project": {"type": "string", "maxLength": MAX_TEXT},
        "area": {"enum": ["ownership", "understanding", "design_reasoning", "job_fit"]},
    },
}

_GRADE = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "level_shown",
        "consistency",
        "self_disclosure",
        "matched_keys",
        "quotes",
        "rationale",
    ],
    "properties": {
        "project": {"type": "string", "maxLength": MAX_TEXT},
        "area": {"enum": ["ownership", "understanding", "design_reasoning", "job_fit"]},
        "target_level": {"type": "integer", "minimum": 1, "maximum": 4},
        "level_shown": {"type": "integer", "minimum": 0, "maximum": 4},
        "consistency": {
            "enum": ["consistent", "contradicts_code", "unsupported", "not_applicable"]
        },
        "self_disclosure": {"enum": ["none", "not_author"]},
        "matched_keys": {"type": "integer", "minimum": 0, "maximum": 8},
        "quotes": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
        "rationale": {"type": "string", "maxLength": 400},
    },
}

CALL_SCHEMAS = {
    "claim_check": {
        "type": "object",
        "additionalProperties": False,
        "required": ["checks"],
        "properties": {
            "checks": {
                "type": "array",
                "maxItems": 8,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "claim_index",
                        "path",
                        "start_line",
                        "end_line",
                        "quote",
                    ],
                    "properties": {
                        "claim_index": {"type": "integer", "minimum": 0, "maximum": 64},
                        "path": {"type": "string", "maxLength": 400},
                        "start_line": {"type": "integer", "minimum": 1},
                        "end_line": {"type": "integer", "minimum": 1},
                        "quote": {"type": "string", "maxLength": 400},
                    },
                },
            }
        },
    },
    "claims": {
        "type": "object",
        "additionalProperties": False,
        "required": ["claims"],
        "properties": {"claims": {"type": "array", "items": _CLAIM, "maxItems": 20}},
    },
    "jd_requirements": {
        "type": "object",
        "additionalProperties": False,
        "required": ["requirements"],
        "properties": {
            "requirements": {"type": "array", "items": _REQUIREMENT, "maxItems": 30}
        },
    },
    "brief_summary": {
        "type": "object",
        "additionalProperties": False,
        "required": ["summary"],
        "properties": {"summary": {"type": "string", "maxLength": MAX_SUMMARY}},
    },
    "question_bank": {
        "type": "object",
        "additionalProperties": False,
        "required": ["questions"],
        "properties": {
            "questions": {"type": "array", "items": _QUESTION, "maxItems": 10}
        },
    },
    "grade": _GRADE,
}
