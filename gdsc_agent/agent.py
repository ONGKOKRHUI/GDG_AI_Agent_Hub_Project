import datetime
from typing import List, Dict, Any
from google.adk.agents import LlmAgent
from google.adk.models.google_llm import Gemini
from google.adk.tools import AgentTool, FunctionTool, google_search
from google.adk.tools.tool_context import ToolContext
# Removed preload_memory, we will use a callback instead
# from google.adk.tools.memory_tools import preload_memory
from google.adk.apps.app import App, EventsCompactionConfig
from google.adk.plugins.logging_plugin import LoggingPlugin
from google.genai import types
# NEW IMPORTS for the callback
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest


# --- MOCKED DATA SOURCES (No changes) ---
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
MOCK_CLUB_INFO_DOC = """
About GDSC University: We are a student-led community focused on learning Google technologies.
How to join: Just show up to an event! You can also join our Discord server.
Who are the leads: The club is led by Sam (President) and Alex (Vice President).
What we do: We host workshops, study jams, and speaker sessions on topics like AI, Cloud, Mobile, and Web development.
"""

# --- SPECIALIST TOOLS (No changes) ---
def get_upcoming_events() -> List[Dict[str, str]]:
    """
    Retrieves the list of all upcoming GDSC events from the club's calendar.
    Returns a list of event dictionaries, each with a name, date, location, and description.
    """
    print("Tool Call: `get_upcoming_events` executed.")
    return MOCK_EVENT_CALENDAR

def find_club_info(query: str) -> str:
    """
    Searches the club's official info document to answer Frequently Asked Questions (FAQs).
    Use this for questions about how to join, who the leads are, or the club's purpose.
    """
    print(f"Tool Call: `find_club_info` executed with query: {query}")
    if "join" in query.lower():
        return "How to join: Just show up to an event! You can also join our Discord server."
    if "lead" in query.lower() or "who" in query.lower():
        return "Who are the leads: The club is led by Sam (President) and Alex (Vice President)."
    if "about" in query.lower() or "purpose" in query.lower():
        return "About GDSC University: We are a student-led community focused on learning Google technologies."
    return "I couldn't find specific information about that in the club info document."

def save_user_info(tool_context: ToolContext, name: str, interests: List[str]) -> Dict[str, str]:
    """
    Saves the user's name and technical interests to the session state.
    This helps to personalize the conversation.
    """
    print(f"Tool Call: `save_user_info` executed. Saving {name} / {interests}")
    tool_context.state["user_name"] = name
    tool_context.state["user_interests"] = interests
    return {"status": "success", "message": f"Saved info for {name}."}

# --- SPECIALIST AGENTS (No changes) ---
event_manager_agent = LlmAgent(
    model=Gemini(model="gemini-2.5-flash-lite"),
    name="EventManagerAgent",
    description="A specialist for finding and listing GDSC event details.",
    instruction="You are an event manager. Your ONLY job is to call the `get_upcoming_events` tool and present the event list clearly.",
    tools=[get_upcoming_events],
    output_key="event_info"
)
club_info_agent = LlmAgent(
    model=Gemini(model="gemini-2.5-flash-lite"),
    name="ClubInfoAgent",
    description="A specialist for answering FAQs about the GDSC club.",
    instruction="You are a club historian. Your ONLY job is to use the `find_club_info` tool to answer the user's question about the club.",
    tools=[find_club_info],
    output_key="club_info"
)
tech_support_agent = LlmAgent(
    model=Gemini(model="gemini-2.5-flash-lite"),
    name="TechSupportAgent",
    description="A specialist for general technical questions.",
    instruction="You are a Google tech expert. Your ONLY job is to use `Google Search` to answer technical questions.",
    tools=[google_search],
    output_key="tech_info"
)

# --- [NEW CODE] - THE CALLBACK FIX (Day 3 Pattern) ---

async def add_memory_and_defaults_callback(
    callback_context: CallbackContext, llm_request: LlmRequest
):
    """
    This callback runs BEFORE the LLM call. It:
    1. Gets the current session state.
    2. Sets default values for 'user_name' and 'user_interests' if they don't exist.
    3. Searches long-term memory for any *additional* facts.
    4. Injects all this info into the system instruction for the LLM.
    """
    state = callback_context._invocation_context.session.state
    memory_service = callback_context._invocation_context.memory_service
    
    # 1. Get info from session state, providing defaults to prevent KeyErrors
    name = state.get("user_name", "Guest")
    interests = state.get("user_interests", ["getting started"])

    # 2. Search long-term memory for other relevant facts
    memory_facts = []
    if memory_service:
        try:
            search_response = await memory_service.search_memory(
                app_name=callback_context.app_name,
                user_id=callback_context.user_id,
                query=f"Facts about user {name}"
            )
            for mem in search_response.memories:
                if mem.content and mem.content.parts:
                    memory_facts.append(mem.content.parts[0].text)
        except Exception as e:
            print(f"Warning: Memory search failed. {e}")
            
    # 3. Build the new personalization block
    personalization_block = f"""
    PERSONALIZATION:
    - The user's name is {name}.
    - The user is interested in {interests}.
    """
    
    if memory_facts:
        personalization_block += "\nADDITIONAL MEMORY:\n" + "\n".join(
            f"- {fact}" for fact in memory_facts
        )

    # 4. Inject this block into the system instruction
    # We find the original placeholder and replace it.
    original_instruction = llm_request.config.system_instruction or ""
    llm_request.config.system_instruction = original_instruction.replace(
        "{PERSONALIZATION_BLOCK}", personalization_block
    )

# --- ROOT AGENT (Updated) ---

root_agent = LlmAgent(
    model=Gemini(model="gemini-2.5-flash-lite", retry_options=types.HttpRetryOptions(attempts=3)),
    name="GdscHubAgent",
    description="The main assistant for the GDSC University club.",
    instruction="""
    You are the primary assistant for the Google Developer Student Club (GDSC) at University.
    Your tone is friendly, helpful, and enthusiastic.

    {PERSONALIZATION_BLOCK}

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
        # We removed preload_memory. The callback handles it now.
    ],
    # We added the callback here.
    before_model_callback=add_memory_and_defaults_callback,
)

# --- APP CONFIGURATION (No changes) ---
app = App(
    name="gdsc-hub-agent",
    root_agent=root_agent,
    events_compaction_config=EventsCompactionConfig(
        compaction_interval=5,
        overlap_size=1
    ),
    plugins=[
        LoggingPlugin()
    ]
)