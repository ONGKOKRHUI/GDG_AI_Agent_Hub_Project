import asyncio
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.memory import InMemoryMemoryService
from google.genai import types

# Import the 'app' and 'root_agent' from our agent.py file
# Note: We import 'app' for a production-like test, but 'root_agent' would also work
from agent import app, root_agent 

# --- CONFIGURATION (Day 3) ---
# For this local test, we use IN-MEMORY services.
# In production (Day 5), Agent Engine provides these for you.
session_service = InMemorySessionService()
memory_service = InMemoryMemoryService()

# The Runner connects all the pieces
runner = Runner(
    app=app,  # Use the 'App' object for a full test
    session_service=session_service,
    memory_service=memory_service,
)

USER_ID = "local_test_user"

async def run_conversation(session_id: str, query: str):
    """Helper function to run a single turn in a conversation."""
    print(f"\n--- User Query (Session: {session_id}) ---\n{query}")
    print("\n--- Agent Response ---")
    
    query_content = types.Content(role="user", parts=[types.Part(text=query)])
    
    # This creates the session if it doesn't exist, or gets it if it does
    try:
        session = await session_service.create_session(
            app_name=app.name, user_id=USER_ID, session_id=session_id
        )
    except Exception:
        session = await session_service.get_session(
            app_name=app.name, user_id=USER_ID, session_id=session_id
        )

    # Stream the agent's response
    async for event in runner.run_async(
        user_id=USER_ID, session_id=session.id, new_message=query_content
    ):
        if event.is_final_response() and event.content:
            for part in event.content.parts:
                if part.text and part.text != "None":
                    print(part.text)
    
    return session

async def main():
    # --- Conversation 1: Onboarding & Saving to Memory ---
    print("=========================================================")
    print("CONVERSATION 1: Onboarding a new member")
    print("=========================================================")
    
    session_id_1 = "session_sam"
    
    # Turn 1: Ask about the club
    await run_conversation(
        session_id_1, 
        "Hi! What is this club about?"
    )
    
    # Turn 2: Introduce self (triggers `save_user_info` tool)
    await run_conversation(
        session_id_1, 
        "Cool! My name is Sam and I'm interested in AI and Web Development."
    )
    
    # Turn 3: Ask a question (proves `session.state` works)
    await run_conversation(
        session_id_1, 
        "Great. So, what's the next event?"
    )
    
    # --- (Day 3) Manual Memory Ingestion ---
    # Now, let's "end" the session and save it to long-term memory
    print("\n--- [System: Saving Sam's session to long-term memory...]")
    session_to_save = await session_service.get_session(
        app_name=app.name, user_id=USER_ID, session_id=session_id_1
    )
    await memory_service.add_session_to_memory(session_to_save)
    print("--- [System: Save complete.]")


    # --- Conversation 2: Testing Long-Term Memory ---
    print("\n=========================================================")
    print("CONVERSATION 2: A different session, days later...")
    print("=========================================================")
    
    session_id_2 = "session_sam_returns"
    
    # Turn 1: New session. Agent should know the user's name via `preload_memory`
    await run_conversation(
        session_id_2, 
        "Hi, it's me again. What's the latest tech news on Flutter?"
    )
    
    # Turn 2: Test routing to a different specialist
    await run_conversation(
        session_id_2, 
        "Thanks! And how do I join the club?"
    )


if __name__ == "__main__":
    asyncio.run(main())