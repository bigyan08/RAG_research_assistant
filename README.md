# RAG_research_assistant
Simple RAG based research assistant that can answer queries regarding thousands of research papers from arxiv


## Setup
1. Clone the repository:
   ```bash
   git clone
   ```

2. Navigate to the project directory:
   ```bash
   cd RAG_research_assistant
   ```

3. Create and activate virtual environment:
   ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows use `venv\Scripts\activate`
    ```
4. Install the required packages:
    ```bash
    pip install -r requirements.txt
    ```
5. Download necessary models and data:
    - Download the pre-trained language model and vector store as specified in the code.
    - Store the (index.faiss, index.pkl) in ./data/faiss_index/

6. Set up environment variables:
    ```
    GOOGLE_API_KEY=your_google_api_key
    ```

