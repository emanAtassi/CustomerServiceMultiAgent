import os
from IPython.display import Image, display
# from langchain_core.runnables.graph import MermaidDrawMethod
import nest_asyncio
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_chroma import Chroma

# Import the embedding model from Together AI
# NOTE: Adjust this import to use a different embedding model
# from langchain_together import TogetherEmbeddings

# Initialize the embedding model using Alibaba's GTE ModernBERT base model
# This model is used to convert text into vector representations for similarity search
# EMBEDDING_MODEL = TogetherEmbeddings(
#     model="Alibaba-NLP/gte-modernbert-base",
# )

# List of URLs containing LangGraph documentation
# These URLs cover tutorials, concepts, and guides for the LangGraph framework
LANGGRAPH_DOCS = [
    "https://langchain-ai.github.io/langgraph/",  # Main documentation page
    "https://langchain-ai.github.io/langgraph/tutorials/customer-support/customer-support/",  # Customer support tutorial
    "https://langchain-ai.github.io/langgraph/tutorials/chatbots/information-gather-prompting/",  # Chatbot tutorial
    "https://langchain-ai.github.io/langgraph/tutorials/code_assistant/langgraph_code_assistant/",  # Code assistant tutorial
    "https://langchain-ai.github.io/langgraph/tutorials/multi_agent/multi-agent-collaboration/",  # Multi-agent collaboration
    "https://langchain-ai.github.io/langgraph/tutorials/multi_agent/agent_supervisor/",  # Agent supervisor pattern
    "https://langchain-ai.github.io/langgraph/tutorials/multi_agent/hierarchical_agent_teams/",  # Hierarchical agent teams
    "https://langchain-ai.github.io/langgraph/tutorials/plan-and-execute/plan-and-execute/",  # Plan and execute pattern
    "https://langchain-ai.github.io/langgraph/tutorials/rewoo/rewoo/",  # ReWOO (Reasoning WithOut Observation) tutorial
    "https://langchain-ai.github.io/langgraph/tutorials/llm-compiler/LLMCompiler/",  # LLM Compiler tutorial
    "https://langchain-ai.github.io/langgraph/concepts/high_level/",  # High-level concepts
    "https://langchain-ai.github.io/langgraph/concepts/low_level/",  # Low-level concepts
    "https://langchain-ai.github.io/langgraph/concepts/agentic_concepts/",  # Agentic concepts
    "https://langchain-ai.github.io/langgraph/concepts/human_in_the_loop/",  # Human-in-the-loop concepts
    "https://langchain-ai.github.io/langgraph/concepts/multi_agent/",  # Multi-agent concepts
    "https://langchain-ai.github.io/langgraph/concepts/persistence/",  # Persistence concepts
    "https://langchain-ai.github.io/langgraph/concepts/streaming/",  # Streaming concepts
    "https://langchain-ai.github.io/langgraph/concepts/faq/"  # Frequently asked questions
]

def get_langgraph_docs_retriever():
    """
    Loads or creates a retriever for LangGraph documentation using a persisted Chroma vectorstore.
    
    This function implements a caching mechanism:
    1. If a vectorstore already exists on disk, it loads and returns it
    2. If no vectorstore exists, it downloads the documentation, creates embeddings,
       stores them in a vectorstore, and persists it to disk for future use

    Returns:
        Retriever: A retriever object for querying the LangGraph documentation using similarity search
    """
    # Check if the vectorstore directory already exists on disk
    # This allows us to skip the expensive document loading and embedding process
    if os.path.exists("langgraph-docs-db"):
        print("Loading vectorstore from disk...")
        # Load the existing vectorstore from the persistent directory
        vectorstore = Chroma(
            collection_name="langgraph-docs",  # Name of the collection in the vectorstore
            embedding_function=EMBEDDING_MODEL,  # Embedding model for query encoding
            persist_directory="langgraph-docs-db"  # Directory where the vectorstore is saved
        )
        # Return a retriever interface for the vectorstore
        # lambda_mult=0 disables the MMR (Maximum Marginal Relevance) diversity filter
        return vectorstore.as_retriever(lambda_mult=0)

    # If vectorstore doesn't exist, create it from scratch
    print("Creating new vectorstore from documentation...")
    
    # Download and load documents from each URL in LANGGRAPH_DOCS
    # WebBaseLoader fetches the content from web pages and converts them to Document objects
    docs = [WebBaseLoader(url).load() for url in LANGGRAPH_DOCS]
    
    # Flatten the list of lists into a single list of documents
    # Each WebBaseLoader.load() returns a list, so we need to flatten the nested structure
    docs_list = [item for sublist in docs for item in sublist]
    
    # Split documents into smaller chunks for better retrieval performance
    # Smaller chunks allow for more precise similarity matching
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=200,  # Maximum tokens per chunk (small chunks for precise retrieval)
        chunk_overlap=0  # No overlap between chunks to avoid redundancy
    )
    doc_splits = text_splitter.split_documents(docs_list)
    
    # Create a new Chroma vectorstore with the specified configuration
    vectorstore = Chroma(
        collection_name="langgraph-docs",  # Name of the collection
        embedding_function=EMBEDDING_MODEL,  # Embedding model for converting text to vectors
        persist_directory="langgraph-docs-db"  # Directory to persist the vectorstore
    )
    
    # Add the split documents to the vectorstore
    # This creates embeddings for each chunk and stores them in the vector database
    vectorstore.add_documents(doc_splits)
    print("Vectorstore created and persisted to disk")
    
    # Return a retriever interface for the new vectorstore
    return vectorstore.as_retriever(lambda_mult=0)

def show_graph(graph, xray=False):
    # Display a visualization of the compiled graph.
    # Save graph as PNG file
    graph_png = graph.get_graph().draw_mermaid_png()
    with open("music_workflow_graph.png", "wb") as f:
        f.write(graph_png)
    print("Graph saved to music_workflow_graph.png")

    