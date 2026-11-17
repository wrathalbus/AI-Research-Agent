import streamlit as st
import json
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from src.graph.workflow import ResearchGraph

st.set_page_config(
    page_title="AI Research Agent",
    page_icon="🔬",
    layout="wide"
)

# Sidebar configuration
with st.sidebar:
    st.title("⚙️ Settings")
    st.markdown("Configure your AI Research Analyst environment.")
    
    current_provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    provider = st.selectbox(
        "LLM Provider",
        options=["gemini", "ollama"],
        index=0 if current_provider == "gemini" else 1
    )
    os.environ["LLM_PROVIDER"] = provider
    
    if provider == "gemini":
        gemini_key = st.text_input(
            "Google API Key",
            value=os.getenv("GOOGLE_API_KEY", ""),
            type="password"
        )
        if gemini_key:
            os.environ["GOOGLE_API_KEY"] = gemini_key
            
        gemini_model = st.text_input(
            "Gemini Model",
            value=os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        )
        os.environ["GEMINI_MODEL"] = gemini_model
        
        gemini_ctx = st.number_input(
            "Context Window (Tokens)",
            value=int(os.getenv("GEMINI_CONTEXT_WINDOW", "1048576")),
            step=10000
        )
        os.environ["GEMINI_CONTEXT_WINDOW"] = str(int(gemini_ctx))
    else:
        ollama_model = st.text_input(
            "Ollama Model",
            value=os.getenv("OLLAMA_MODEL", "llama3.1:8b")
        )
        os.environ["OLLAMA_MODEL"] = ollama_model
        
        ollama_url = st.text_input(
            "Ollama Base URL",
            value=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        )
        os.environ["OLLAMA_BASE_URL"] = ollama_url
        
        ollama_ctx = st.number_input(
            "Context Window (Tokens)",
            value=int(os.getenv("OLLAMA_CONTEXT_WINDOW", "131072")),
            step=4096
        )
        os.environ["OLLAMA_CONTEXT_WINDOW"] = str(int(ollama_ctx))
        
        st.divider()
    st.subheader("📊 Observability (LangSmith)")
    langsmith_tracing = st.toggle(
        "Enable LangSmith Tracing",
        value=os.getenv("LANGSMITH_TRACING", "true").lower() == "true"
    )
    os.environ["LANGSMITH_TRACING"] = "true" if langsmith_tracing else "false"

    langsmith_key = st.text_input(
        "LangSmith API Key",
        value=os.getenv("LANGSMITH_API_KEY", ""),
        type="password"
    )
    if langsmith_key:
        os.environ["LANGSMITH_API_KEY"] = langsmith_key

    langsmith_project = st.text_input(
        "LangSmith Project",
        value=os.getenv("LANGSMITH_PROJECT", "Research-agent")
    )
    os.environ["LANGSMITH_PROJECT"] = langsmith_project

    st.divider()
    st.caption("🔍 Powered by DuckDuckGo Web Search & LangGraph")

# Main Page
st.title("🔬 AI Research Agent")
st.markdown("Deep research analyst that plans sub-questions, searches the live web, synthesizes findings, and verifies facts.")

# Search Input
query = st.text_input("Enter your research topic or question:", placeholder="e.g. Latest breakthroughs in quantum computing 2025")

if st.button("🚀 Start Research", type="primary", use_container_width=True):
    if not query.strip():
        st.warning("Please enter a research topic first.")
    else:
        with st.status("🔍 Conducting comprehensive research...", expanded=True) as status:
            try:
                st.write("Initializing agent workflow...")
                graph = ResearchGraph()
                
                st.write("Decomposing query and querying the web...")
                report = graph.run(query)
                
                if "error" in report and report["error"]:
                    status.update(label="❌ Research Failed", state="error", expanded=True)
                    st.error(f"Error during research: {report['error']}")
                else:
                    status.update(label="✅ Research Complete!", state="complete", expanded=False)
                    
                    # Store latest report in session state
                    st.session_state["latest_report"] = report

            except Exception as e:
                status.update(label="❌ Error occurred", state="error", expanded=True)
                st.error(str(e))

# Display Report
if "latest_report" in st.session_state:
    report = st.session_state["latest_report"]
    st.divider()
    
    # Header metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        confidence = report.get("metadata", {}).get("confidence", "UNKNOWN")
        st.metric("Fact-Check Confidence", confidence)
    with col2:
        total_sources = report.get("metadata", {}).get("total_sources", len(report.get("sources", [])))
        st.metric("Sources Analyzed", total_sources)
    with col3:
        sub_q_count = report.get("metadata", {}).get("sub_questions_explored", "-")
        st.metric("Sub-Questions Explored", sub_q_count)

    tab_summary, tab_fact_check, tab_sources, tab_raw = st.tabs([
        "📝 Synthesis & Summary",
        "✓ Fact Verification",
        "📚 Sources & Citations",
        "💾 Raw JSON"
    ])

    with tab_summary:
        st.subheader("Executive Research Summary")
        st.markdown(report.get("summary", "No summary generated."))

    with tab_fact_check:
        st.subheader("Critic Agent Verification")
        fact_check = report.get("fact_check", {})
        
        verified = fact_check.get("verified_claims", [])
        unverified = fact_check.get("unverified_claims", [])
        contradictions = fact_check.get("contradictions", [])
        
        if verified:
            st.markdown("##### 🟢 Verified Claims")
            for claim in verified:
                st.success(f"✓ {claim}")
                
        if unverified:
            st.markdown("##### 🟡 Unverified Claims")
            for claim in unverified:
                st.warning(f"? {claim}")
                
        if contradictions:
            st.markdown("##### 🔴 Contradictions / Conflicting Info")
            for claim in contradictions:
                st.error(f"✗ {claim}")
                
        if not verified and not unverified and not contradictions:
            st.info("No detailed fact-check claims parsed.")

    with tab_sources:
        st.subheader("Cited Sources")
        sources = report.get("sources", [])
        if sources:
            for s in sources:
                st.markdown(f"- {s}")
        else:
            st.info("No sources recorded.")

    with tab_raw:
        st.json(report)
        st.download_button(
            label="📥 Download Report JSON",
            data=json.dumps(report, indent=2),
            file_name=f"research_report_{hash(report.get('query', 'query'))}.json",
            mime="application/json"
        )

