from dotenv import load_dotenv # Import function to load environment variables
from langchain_openai import ChatOpenAI # Import the OpenAI chat model
import os
from openai import OpenAI
# Initializing `InMemoryStore

# Load environment variables from the .env file. The `override=True` argument
# ensures that variables from the .env file will overwrite existing environment variables.
load_dotenv(dotenv_path=".env", override=True)

# Initialize the ChatOpenAI model. We're using a specific model from Llama 3.3 series.
# This `model` object will be used throughout the notebook for all LLM interactions.
api_key = os.getenv("GPT_OSS_API_KEY")

# llm = OpenAI(
#   base_url="https://openrouter.ai/api/v1",
#   api_key=api_key,
#   temperature=0
# )


llm = ChatOpenAI(
    model="openai/gpt-oss-20b:free",
    openai_api_key=api_key,
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0
)

