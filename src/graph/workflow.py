from langgraph.graph import StateGraph, END
from typing import Dict
from .state import ResearchState
from src.agents.planner import ResearchPlanner
from src.agents.synthesizer import InformationSynthesizer
from src.agents.critic import FactCritic
from src.retriever.hybrid import HybridRetriever

class ResearchGraph:
    def __init__(self):
        self.planner = ResearchPlanner()
        self.retriever = HybridRetriever()
        self.synthesizer = InformationSynthesizer()
        self.critic = FactCritic()
        self.graph = self._build_graph()
    
    def _build_graph(self):
        workflow = StateGraph(ResearchState)
        
        workflow.add_node("plan", self._plan_node)
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("synthesize", self._synthesize_node)
        workflow.add_node("verify", self._verify_node)
        workflow.add_node("report", self._report_node)
        
        workflow.set_entry_point("plan")
        workflow.add_edge("plan", "retrieve")
        workflow.add_conditional_edges(
            "retrieve",
            self._should_continue,
            {
                "continue": "retrieve",
                "synthesize": "synthesize"
            }
        )
        workflow.add_edge("synthesize", "verify")
        workflow.add_edge("verify", "report")
        workflow.add_edge("report", END)
        
        return workflow.compile()
    
    def _plan_node(self, state: ResearchState) -> Dict:
        print("📋 Planning research...")
        sub_questions = self.planner.plan(state["query"])
        return {
            "sub_questions": sub_questions,
            "current_step": 0,
            "all_sources": []
        }
    
    def _retrieve_node(self, state: ResearchState) -> Dict:
        step = state["current_step"]
        question = state["sub_questions"][step]["question"]
        print(f"🔍 Retrieving: {question}")
        sources = self.retriever.retrieve(question, use_web=True)
        return {
            "all_sources": sources,
            "current_step": step + 1
        }
    
    def _should_continue(self, state: ResearchState) -> str:
        if state["current_step"] >= len(state["sub_questions"]):
            return "synthesize"
        return "continue"
    
    def _synthesize_node(self, state: ResearchState) -> Dict:
        print("🧠 Synthesizing findings...")
        synthesis = self.synthesizer.synthesize(state["query"], state["all_sources"])
        return {"synthesis": synthesis}
    
    def _verify_node(self, state: ResearchState) -> Dict:
        print("✓ Verifying facts...")
        fact_check = self.critic.verify_synthesis(state["synthesis"], state["all_sources"])
        return {"fact_check": fact_check}
    
    def _report_node(self, state: ResearchState) -> Dict:
        print("📄 Generating report...")
        citations = []
        for i, source in enumerate(state["all_sources"]):
            citation = f"[{i+1}] "
            if source.get('title'):
                citation += source['title']
            if source.get('url'):
                citation += f" - {source['url']}"
            citations.append(citation)
        
        report = {
            "query": state["query"],
            "summary": state["synthesis"],
            "fact_check": state["fact_check"],
            "sources": citations[:10],
            "metadata": {
                "total_sources": len(state["all_sources"]),
                "sub_questions_explored": len(state["sub_questions"]),
                "confidence": state["fact_check"].get("overall_confidence", "UNKNOWN")
            }
        }
        return {"final_report": report}
    
    def run(self, query: str) -> Dict:
        initial_state = {
            "query": query,
            "sub_questions": [],
            "current_step": 0,
            "all_sources": [],
            "synthesis": "",
            "fact_check": {},
            "final_report": {},
            "error": ""
        }
        
        try:
            final_state = self.graph.invoke(initial_state)
            return final_state["final_report"]
        except Exception as e:
            print(f"Error: {e}")
            return {"error": str(e)}