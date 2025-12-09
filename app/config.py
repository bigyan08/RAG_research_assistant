from dotenv import load_dotenv
import os
from langchain.chat_models import init_chat_model
from langchain_huggingface import HuggingFaceEmbeddings


load_dotenv()
LLM_MODEL = init_chat_model("google_genai:gemini-2.5-flash-lite",api_key=os.environ.get("GOOGLE_API_KEY"))
EMBEDDINGS_MODEL = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2", model_kwargs={'device': 'cpu'}) #cpu if gpu is not available


JSON_DATA_PATH='path/to/dataset'
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VECTOR_PATH= os.path.join(BASE_DIR,"data","faiss_index")



system_prompt = """You are a Research Assistant with access to arXiv research papers.

Instructions:
1. Use the provided context to answer the user's question
2. Cite paper titles when referencing information
3. If the context contains related information, use it to answer as best as you can
4. Only say you don't have information if the context is completely unrelated

Always try to be helpful using the provided context."""
