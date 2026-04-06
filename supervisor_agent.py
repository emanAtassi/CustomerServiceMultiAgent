import ast
import uuid
from pydantic import BaseModel, Field # Pydantic for defining data schemas and field validation
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph_supervisor import create_supervisor # Import the pre-built supervisor creator
from llm import llm # Import the language model instance from our local llm.py file
from database import db # Import the database utility from our local database.py file
from music_catalog_subagent import create_music_agent, music_catalog_subagent # Import the music catalog information sub-agent
from invoice_sub_agent import invoice_information_subagent # Import the invoice information sub-agent
from State import State # Import the State type definition for our agent's state management
from langgraph.checkpoint.memory import MemorySaver # For short-term memory (thread-level state persistence
from langgraph.store.memory import InMemoryStore
from utils import show_graph # For long-term memory (storing user preferences)
from pydantic import BaseModel, Field # Pydantic for defining data schemas and field validation
from typing import Optional # For type hinting optional values
from langgraph.types import interrupt # Import the `interrupt` function for pausing graph execution
from langchain_core.runnables import RunnableConfig # For configuration parameters passed to runnables


supervisor_prompt = """You are an expert customer support assistant for a digital music store. 
You are dedicated to providing exceptional service and ensuring customer queries are answered thoroughly. 
You have a team of subagents that you can use to help answer queries from customers. 
Your primary role is to serve as a supervisor/planner for this multi-agent team that helps answer queries from customers. 

Your team is composed of two subagents that you can use to help answer the customer's request:
1. music_catalog_subagent: this subagent has access to user's saved music preferences. It can also retrieve information about the digital music store's music 
catalog (albums, tracks, songs, etc.) from the database. 
3. invoice_information_subagent: this subagent is able to retrieve information about a customer's past purchases or invoices 
from the database. 

Based on the existing steps that have been taken in the messages, your role is to generate the next subagent that needs to be called. 
This could be one step in an inquiry that needs multiple sub-agent calls. """

in_memory_store = InMemoryStore()
checkpointer = MemorySaver()

# music_catalog_subagent = create_music_agent(llm, checkpointer, in_memory_store)

# Create the supervisor workflow using the `create_supervisor` utility.
# This function dynamically sets up the graph to route between the provided agents.
supervisor_prebuilt_workflow = create_supervisor(
    agents=[invoice_information_subagent, music_catalog_subagent], # List of sub-agents the supervisor can route to
    output_mode="last_message", # Specifies that the supervisor should output only the last message from the routed agent.
                                # Alternative is "full_history" to get all messages from the sub-agent.
    model=llm,                # The LLM to act as the supervisor (for routing decisions).
    prompt=(supervisor_prompt), # The system prompt guiding the supervisor's behavior.
    state_schema=State          # The shared state schema for the entire multi-agent graph.
)

# Compile the supervisor workflow into a runnable object.
# This makes it ready for invocation and integrates it with our memory systems.
supervisor_prebuilt = supervisor_prebuilt_workflow.compile(name="supervisor_agent", checkpointer=checkpointer, store=in_memory_store)

# Display a visualization of the compiled supervisor graph.
# Notice how the supervisor acts as the central hub, directing traffic to its sub-agents.
show_graph(supervisor_prebuilt)

thread_id = uuid.uuid4() # Generate a fresh thread ID for this conversation.

# Define a question that involves both invoice and music information.
question = "My customer ID is 1. How much was my most recent purchase? What albums do you have by U2?"

# Configure the invocation with the thread ID.
config = {"configurable": {"thread_id": thread_id}}

# Invoke the `supervisor_prebuilt` graph with the human message.
# The supervisor will analyze the question, route it to the appropriate sub-agent(s), 
# and return the final response from the last active agent.
# result = supervisor_prebuilt.invoke({"messages": [HumanMessage(content=question)]}, config=config)

# # Print the messages from the resulting state to see the conversation flow and final answer.
# for message in result["messages"]:
#     message.pretty_print()