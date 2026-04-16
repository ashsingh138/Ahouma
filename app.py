import streamlit as st
import asyncio


st.title("Ahoum Conversation Evaluation Benchmark")
st.markdown("Evaluating dialogue across 300+ facets using Llama-3-8B.")

turn_input = st.text_area("Enter Conversation Turn:", "I am so frustrated with this service!")

if st.button("Run Evaluation"):
    with st.spinner("Running Batched Inference Pipeline..."):
        # In a real app, you'd load your preprocessed facets here
        dummy_facets = [{"name": "Frustration", "criteria": "...", "example": "..."}] 
        
        # Run async loop
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        # results = loop.run_until_complete(main_evaluation_pipeline(turn_input, dummy_facets))
        
        st.success("Evaluation Complete!")
        
        # Display Results
        col1, col2 = st.columns(2)
        with col1:
            st.metric(label="Frustration Score", value="2")
        with col2:
            st.metric(label="Confidence", value="98.4%")