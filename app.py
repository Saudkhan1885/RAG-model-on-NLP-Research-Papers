import streamlit as st
from agent import run_agent  # Core RAG function
import pandas as pd
import os

# Page config for ChatGPT-like look
st.set_page_config(page_title="Ethical NLP Agent", page_icon="🤖", layout="wide")

st.title("🤖 Ethical NLP Agentic RAG Demo")
st.write("Chat with the agent on agentic RAG, hallucinations, or ethical NLP. Responses are grounded in papers with citations & reasoning.")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask about agentic RAG or ethical NLP..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Run agent
    with st.chat_message("assistant"):
        with st.spinner("Retrieving & reasoning..."):
            result = run_agent(prompt)

        # Handle both dict (new) and string (fallback) formats
        if isinstance(result, dict):
            answer = result.get("answer", "")
            references = result.get("references", []) or []
            latency_ms = result.get("latency_ms", None)
        else:
            answer = str(result)
            references = []
            latency_ms = None

        # Main answer
        st.markdown(answer)

        # Expandable reasoning (from answer text)
        if "Plan & Reason step-by-step:" in answer:
            with st.expander("Show Reasoning Steps"):
                st.markdown(answer.split("Final Answer:")[0].strip())

        # Nicely formatted references section with paper titles and links
        if references:
            st.markdown("---")
            st.markdown("#### 📚 Sources used")
            for ref in references:
                title = ref.get("title", ref.get("source", "Unknown"))
                url = ref.get("url", "#")
                score = ref.get("top_score", None)
                
                with st.container():
                    # Create clickable link with title
                    if url and url != "#":
                        st.markdown(f"- [{title}]({url})")
                    else:
                        st.markdown(f"- {title}")
                    
                    # Show similarity score in smaller text
                    if score is not None:
                        st.caption(f"  &nbsp;&nbsp;_(similarity: {score:.3f})_")

        # Add to history (store just the rendered answer + inline refs)
        st.session_state.messages.append({"role": "assistant", "content": answer})

        # Log snippet (if metrics file exists)
        if os.path.exists('agent_logs.jsonl'):
            logs = pd.read_json('agent_logs.jsonl', lines=True)
            latest = logs.iloc[-1]
            st.caption(f"**Latency:** {latest['latency_ms']:.0f}ms | **Model:** {latest['model']}")

# Sidebar: Metrics for Testing
st.sidebar.title("📊 Initial Testing (Manual for 10 Queries)")
st.sidebar.write("Run query, rate, log for experiments (AR/HR/unique papers).")

col1, col2, col3 = st.sidebar.columns(3)
with col1:
    ar = st.slider("AR (1 bad - 5 perfect relevance)", 1, 5, 3)
with col2:
    hr = st.slider("HR (0 faithful - 1 high hallucination)", 0.0, 1.0, 0.2)
with col3:
    unique_papers = st.number_input("Unique Papers in Top-k", 1, 10, 3)

if st.sidebar.button("Log Metric"):
    metric = {
        "timestamp": pd.Timestamp.now().isoformat(),
        "query": prompt or "N/A",
        "ar": ar,
        "hr": hr,
        "unique_papers": unique_papers
    }
    df = pd.read_csv('metrics_log.csv') if os.path.exists('metrics_log.csv') else pd.DataFrame()
    df = pd.concat([df, pd.DataFrame([metric])])
    df.to_csv('metrics_log.csv', index=False)
    st.sidebar.success("Logged!")

# Show Metrics
if os.path.exists('metrics_log.csv'):
    df = pd.read_csv('metrics_log.csv')
    st.sidebar.subheader("Recent Logs")
    st.sidebar.dataframe(df.tail(5))
    st.sidebar.metric("Avg AR", f"{df['ar'].mean():.1f}")
    st.sidebar.metric("Avg HR", f"{df['hr'].mean():.2f}")

# Clear chat
if st.sidebar.button("Clear Chat"):
    st.session_state.messages = []
    st.rerun()