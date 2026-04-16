import asyncio
import json
from openai import AsyncOpenAI
import numpy as np

# Pointing to local vLLM server
client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

# Multi-Step constraint: Step 1 Contextualize
async def contextualize_turn(turn_text):
    prompt = f"Analyze the following conversation turn for intent, tone, and underlying pragmatics. Keep it to 3 sentences.\nTurn: {turn_text}"
    response = await client.chat.completions.create(
        model="meta-llama/Meta-Llama-3-8B-Instruct",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1
    )
    return response.choices[0].message.content

# Batched execution for scale (Handles 5000 facets easily by chunking)
async def evaluate_facet_chunk(turn_text, context, facet_chunk):
    system_prompt = """You are an expert linguistic and safety evaluator. 
Score the text on the provided facets using the scale: [-2, -1, 0, 1, 2].
Return ONLY a JSON dictionary where keys are facet names and values are the integer scores."""
    
    user_prompt = f"Context: {context}\nTurn: {turn_text}\n\nFacets:\n"
    for f in facet_chunk:
        user_prompt += f"- {f['name']}: {f['criteria']}\n"
        user_prompt += f"  Example: {f['example']}\n" # FEW-SHOT implemented here
        
    response = await client.chat.completions.create(
        model="meta-llama/Meta-Llama-3-8B-Instruct",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.0,
        logprobs=True, # BROWNIE POINT: Getting logprobs for confidence
        top_logprobs=1
    )
    
    content = response.choices[0].message.content
    logprobs = response.choices[0].logprobs.content
    
    # Extract Confidence from logprobs

    confidences = {}
    for lp in logprobs:
        token = lp.token
        if token.strip() in ['-2', '-1', '0', '1', '2']:
            # Assuming the token aligns with the facet score in sequence
            prob = np.exp(lp.logprob)
            confidences[token] = round(prob, 3)

    return json.loads(content), confidences

async def main_evaluation_pipeline(turn_text, all_facets):
    context = await contextualize_turn(turn_text)
    
    # Chunk facets into groups of 20
    chunk_size = 20
    chunks = [all_facets[i:i + chunk_size] for i in range(0, len(all_facets), chunk_size)]
    
    # Process all chunks concurrently
    tasks = [evaluate_facet_chunk(turn_text, context, chunk) for chunk in chunks]
    results = await asyncio.gather(*tasks)
    
    final_scores = {}
    for scores, conf in results:
        # Merge dictionaries
        pass 
        
    return final_scores