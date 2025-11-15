import datetime
from typing import List, Dict, Any
from google.adk.agents import LlmAgent
from google.adk.models.google_llm import Gemini
from google.adk.tools import AgentTool, FunctionTool, google_search
from google.adk.tools.tool_context import ToolContext
from google.adk.tools.memory_tools import preload_memory
from google.adk.apps.app import App, EventsCompactionConfig
from google.adk.plugins.logging_plugin import LoggingPlugin
from google.genai import types

# --- MOCKED DATA SOURCES (for our tools) ---

# Mock 1: A "database" of upcoming club events
# In a real project, the tool would call the Google Calendar API.
MOCK_EVENT_CALENDAR = [
    {
        "name": "AI/ML Study Jam",
        "date": "2025-11-20T18:00:00",
        "location": "Room 404, CS Building",
        "description": "Come learn the basics of TensorFlow and Keras. Laptops required!"
    },
    {
        "name": "Flutter Workshop: Build Your First App",
        "date": "2025-11-27T17:30:00",
        "location": "Room 101, Engineering Hall",
        "description": "A hands-on workshop for building a mobile app from scratch. No prior experience needed."
    }
]

# Mock 2: A "document" with club info (for RAG)
# In a real project, this would be a VectorDB.
MOCK_CLUB_INFO_DOC = """
About GDSC University: We are a student-led community focused on learning Google technologies.
How to join: Just show up to an event! You can also join our Discord server.
Who are the leads: The club is led by Sam (President) and Alex (Vice President).
What we do: We host workshops, study jams, and speaker sessions on topics like AI, Cloud, Mobile, and Web development.
"""

# --- SPECIALIST TOOLS (Day 2) ---

def get_upcoming_events() -> List[Dict[str, str]]:
    """
    Retrieves the list of all upcoming GDSC events from the club's calendar.
    Returns a list of event dictionaries, each with a name, date, location, and description.
    """
    # This tool simulates fetching data from a Google Calendar API
    print("Tool Call: `get_upcoming_events` executed.")
    return MOCK_EVENT_CALENDAR

def find_club_info(query: str) -> str:
    """
    Searches the club's official info document to answer Frequently Asked Questions (FAQs).
    Use this for questions about how to join, who the leads are, or the club's purpose.

    Args:
        query: The user's question about the club.

    Returns:
        A string snippet from the document that answers the query, or a "not found" message.
    """
    # This tool simulates a RAG (Retrieval-Augmented Generation) lookup
    print(f"Tool Call: `find_club_info` executed with query: {query}")
    if "join" in query.lower():
        return "How to join: Just show up to an event! You can also join our Discord server."
    if "lead" in query.lower() or "who" in query.lower():
        return "Who are the leads: The club is led by Sam (President) and Alex (Vice President)."
    if "about" in query.lower() or "purpose" in query.lower():
        return "About GDSC University: We are a student-led community focused on learning Google technologies."
    
    return "I couldn't find specific information about that in the club info document."

# --- ROOT AGENT TOOLS (Day 3: State & Memory) ---

def save_user_info(tool_context: ToolContext, name: str, interests: List[str]) -> Dict[str, str]:
    """
    Saves the user's name and technical interests to the session state.
    This helps to personalize the conversation.

    Args:
        name: The user's first name.
        interests: A list of topics the user is interested in (e.g., 'AI', 'Web', 'Cloud').
    
    Returns:
        A dictionary confirming the information was saved.
    """
    print(f"Tool Call: `save_user_info` executed. Saving {name} / {interests}")
    # Write to the session state (short-term scratchpad)
    tool_context.state["user_name"] = name
    tool_context.state["user_interests"] = interests
    return {"status": "success", "message": f"Saved info for {name}."}

# --- SPECIALIST AGENTS (Day 1: Orchestration) ---

# 1. Specialist: Event Manager
event_manager_agent = LlmAgent(
    model=Gemini(model="gemini-2.5-flash-lite"),
    name="EventManagerAgent",
    description="A specialist for finding and listing GDSC event details.",
    instruction="You are an event manager. Your ONLY job is to call the `get_upcoming_events` tool and present the event list clearly.",
    tools=[get_upcoming_events],
    output_key="event_info" # Stores output in session.state["event_info"]
)

# 2. Specialist: Club Info (RAG)
club_info_agent = LlmAgent(
    model=Gemini(model="gemini-2.5-flash-lite"),
    name="ClubInfoAgent",
    description="A specialist for answering FAQs about the GDSC club.",
    instruction="You are a club historian. Your ONLY job is to use the `find_club_info` tool to answer the user's question about the club.",
    tools=[find_club_info],
    output_key="club_info"
)

# 3. Specialist: Tech Support
tech_support_agent = LlmAgent(
    model=Gemini(model="gemini-2.5-flash-lite"),
    name="TechSupportAgent",
    description="A specialist for general technical questions.",
    instruction="You are a Google tech expert. Your ONLY job is to use `Google Search` to answer technical questions.",
    tools=[google_search],
    output_key="tech_info"
)

# --- ROOT AGENT (The Manager) ---

# This agent uses instructions, state, memory, and specialist agents (as tools).
root_agent = LlmAgent(
    model=Gemini(model="gemini-2.5-flash-lite", retry_options=types.HttpRetryOptions(attempts=3)),
    name="GdscHubAgent",
    description="The main assistant for the GDSC University club.",
    instruction="""
    You are the primary assistant for the Google Developer Student Club (GDSC) at University.
    Your tone is friendly, helpful, and enthusiastic.

    PERSONALIZATION:
    - The user's name is {user_name}. Use it when greeting them.
    - The user is interested in {user_interests}. Try to relate answers to these topics if relevant.
    - If you don't know their name, be friendly and ask!

    TASK ROUTING:
    You are a manager. Your job is to delegate tasks to your specialist agents.
    - For questions about EVENTS (e.g., "next workshop", "when is the study jam"):
      Use the `EventManagerAgent`.
    - For questions about THE CLUB (e.g., "how to join", "who are the leads"):
      Use the `ClubInfoAgent`.
    - For TECHNICAL questions (e.g., "what is Kubernetes", "Flutter vs React Native"):
      Use the `TechSupportAgent`.
    - If the user provides their name and interests, use the `save_user_info` tool to remember them.

    RESPONSE:
    Do not mention your specialist agents by name. Just synthesize their findings into a single, helpful response.
    """,
    tools=[
        AgentTool(agent=event_manager_agent),
        AgentTool(agent=club_info_agent),
        AgentTool(agent=tech_support_agent),
        FunctionTool(func=save_user_info),
        preload_memory  # (Day 3) Automatically load user's name/interests from long-term memory
    ],
)

# --- APP CONFIGURATION (Day 3, 4, 5) ---

# This `app` object is what you deploy to Agent Engine
app = App(
    name="gdsc-hub-agent",
    root_agent=root_agent,
    
    # (Day 3) Automatically summarize long conversations
    events_compaction_config=EventsCompactionConfig(
        compaction_interval=5, # Compact after 5 turns
        overlap_size=1         # Keep 1 turn of overlap
    ),
    
    # (Day 4) Automatically add logging for observability
    plugins=[
        LoggingPlugin()
    ]
)