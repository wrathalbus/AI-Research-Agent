from typing import TypedDict, List, Dict, Annotated
import operator

class ResearchState(TypedDict):
    query: str
    sub_questions: List[Dict]
    current_step: int
    all_sources: Annotated[List[Dict], operator.add]
    synthesis: str
    fact_check: Dict
    final_report: Dict
    error: str
