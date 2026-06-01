from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# Defined statuses based on PRD Task 2.7
CRITIC_STATUS_SUCCESS = "SUCCESS"
CRITIC_STATUS_FAILURE_SYNTAX = "FAILURE_SYNTAX"
CRITIC_STATUS_FAILURE_RUNTIME = "FAILURE_RUNTIME"
CRITIC_STATUS_FAILURE_LOGIC = "FAILURE_LOGIC"
CRITIC_STATUS_FAILURE_EVALUATION = "FAILURE_EVALUATION"


# --- Single source helpers defined early so dataclass can reference ---
from typing import Any as _Any, Optional as _Optional, Dict as _Dict

def normalize_critic_report(report: _Any) -> "CriticReport":
    if isinstance(report, CriticReport):
        return report
    if not isinstance(report, dict):
        return CriticReport(status="UNKNOWN", score=0.0, summary="Invalid report input normalized")
    d = dict(report)
    status = d.pop("overall_status", None) or d.pop("status", "UNKNOWN")
    score_val = d.pop("quantitative_score", None)
    if score_val is None:
        score_val = d.pop("score", 0.0)
    try:
        score = float(score_val)
    except Exception:
        score = 0.0
    err = d.pop("error_details", None)
    if isinstance(err, str):
        err = {"type": "generic", "message": err}
    elif not isinstance(err, dict):
        err = None
    d["status"] = status
    d["score"] = score
    d["error_details"] = err
    known = {"test_results", "summary", "execution_stdout", "execution_stderr",
             "generated_test_specifications", "function_to_test", "generated_code_for_report"}
    extras = {k: v for k, v in d.items() if k in known}
    try:
        return CriticReport(status=status, score=score, error_details=err, **extras)
    except Exception:
        return CriticReport(status=status, score=score, error_details=err)

def normalize_plan(plan: _Optional[_Dict[str, _Any]]) -> _Dict[str, _Any]:
    if not isinstance(plan, dict):
        return {"steps": [], "plan_steps": [], "requirements": [], "approach": ""}
    steps = plan.get("steps") or plan.get("plan_steps") or []
    if isinstance(steps, str):
        steps = [s.strip() for s in steps.splitlines() if s.strip()] or ([steps] if steps else [])
    if not isinstance(steps, list):
        steps = [str(steps)]
    norm = dict(plan)
    norm["steps"] = steps
    norm["plan_steps"] = steps
    return norm

STATUS_SUCCESS = CRITIC_STATUS_SUCCESS
STATUS_CRITICAL_SYNTAX_ERROR = "CRITICAL_SYNTAX_ERROR"
STATUS_CRITICAL_RUNTIME_ERROR = "CRITICAL_RUNTIME_ERROR"
STATUS_LOGICAL_ERROR = "LOGICAL_ERROR"
NO_TESTS_FOUND = "NO_TESTS_FOUND"


@dataclass
class CriticReport:
    """
    Structured report from the Critic agent, detailing the evaluation of generated code.
    """
    status: str  # e.g., SUCCESS, FAILURE_SYNTAX, FAILURE_RUNTIME, FAILURE_LOGIC
    score: float  # Quantifiable score (0.0 to 1.0) as per PRD Task 2.6
    
    error_details: Optional[Dict[str, str]] = None # E.g., {"type": "SyntaxError", "message": "...", "traceback": "..."}
    test_results: Optional[List[Dict[str, Any]]] = field(default_factory=list) # E.g., [{"input": ..., "expected": ..., "actual": ..., "pass": True/False}]
    summary: Optional[str] = None # Concise summary of issues
    
    # Additional fields found in actual Critic output
    execution_stdout: Optional[str] = None
    execution_stderr: Optional[str] = None
    generated_test_specifications: Optional[List[Dict[str, Any]]] = field(default_factory=list)
    function_to_test: Optional[str] = None
    generated_code_for_report: Optional[str] = None

    def is_failure(self) -> bool:
        """
        Determines if the report indicates a failure.
        """
        return self.status != CRITIC_STATUS_SUCCESS

    @classmethod
    def from_dict(cls, d):
        """Delegates to package normalizer for alias handling."""
        return normalize_critic_report(d)
