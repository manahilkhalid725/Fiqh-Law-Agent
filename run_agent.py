from rag_fiqh_icg_pipeline import create_index_from_folder, RAGAgent, config
import os

# --- Configuration ---
# Update config to use OpenAI model
config.openai_model = "gpt-4o-mini"  # Change to "gpt-4" for more quality if needed

# --- Step 1: Build FAISS index ---
print("Indexing documents in data/ ... This may take a few minutes.")
v = create_index_from_folder('data', index_save_path='faiss_index.bin')
print("Index built and saved to faiss_index.bin")

# --- Step 2: Create the RAG agent using OpenAI ---
agent = RAGAgent(v, config, generator='openai')

# --- Step 3: Ask a test question ---
question = "Is zakat due on business inventory according to the Maliki school?"
result = agent.ask(question)

# --- Step 4: Print output ---
print("\nQUESTION:", question)
print("\nANSWER:\n", result['answer'])
print("\nSOURCES:", result['sources'])
print("\nCONFIDENT:", result['confident'], "TOP_SCORE:", result.get('top_score'))
