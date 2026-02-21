from src.graph.workflow import ResearchGraph
import json
from dotenv import load_dotenv

load_dotenv()

def main():
    print("🤖 AI Research Analyst (Free/Local)")
    print("=" * 50)
    
    graph = ResearchGraph()
    
    while True:
        query = input("\n📝 Enter your research question (or 'quit'): ")
        
        if query.lower() in ['quit', 'exit', 'q']:
            break
        
        print("\n🔬 Researching...\n")
        report = graph.run(query)
        
        if "error" in report:
            print(f"❌ Error: {report['error']}")
            continue
        
        print("\n" + "=" * 50)
        print("📊 RESEARCH REPORT")
        print("=" * 50)
        print(f"\n📌 Query: {report['query']}")
        print(f"\n📝 Summary:\n{report['summary']}")
        print(f"\n✓ Confidence: {report['metadata']['confidence']}")
        print(f"\n📚 Sources ({len(report['sources'])}):")
        for citation in report['sources']:
            print(f"  {citation}")
        
        filename = f"report_{hash(query)}.json"
        with open(filename, 'w') as f:
            json.dump(report, f, indent=2)
        print(f"\n💾 Full report saved to: {filename}")

if __name__ == "__main__":
    main()


## SYSTEM ARCHITECTURE
"""
┌─────────────────────────────────────────────────────────────┐
│                      User Query                              │
└─────────────────┬───────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────────┐
│  PLANNER AGENT: Decomposes into 2-4 sub-questions           │
│  - Analyzes query complexity                                 │
│  - Identifies research priorities                            │
│  - Plans multi-hop reasoning path                            │
└─────────────────┬───────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────────┐
│  RETRIEVAL LOOP (for each sub-question):                     │
│  ┌────────────────────────────────────────────────┐         │
│  │ HYBRID RETRIEVER                                │         │
│  │  ├─ Vector Search (ChromaDB + embeddings)      │         │
│  │  ├─ Web Search (DuckDuckGo)                    │         │
│  │  └─ Deduplication & Ranking                    │         │
│  └────────────────────────────────────────────────┘         │
└─────────────────┬───────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────────┐
│  SYNTHESIZER AGENT: Multi-hop reasoning                      │
│  - Combines information from all sources                     │
│  - Resolves conflicts between sources                        │
│  - Generates comprehensive answer with citations             │
└─────────────────┬───────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────────┐
│  CRITIC AGENT: Fact verification                             │
│  - Verifies claims against sources                           │
│  - Identifies unverified claims                              │
│  - Detects contradictions                                    │
│  - Assigns confidence scores                                 │
└─────────────────┬───────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────────┐
│  FINAL REPORT:                                               │
│  - Summary with citations                                    │
│  - Verified vs unverified claims                             │
│  - Source list                                               │
│  - Confidence metrics                                        │
└─────────────────────────────────────────────────────────────┘
"""