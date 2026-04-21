"""
Social-to-Lead Agent — CLI Entry Point

Usage:
    python main.py           # interactive multi-turn chat
    python main.py --demo    # run built-in demo conversation
"""

import sys

from langchain_core.messages import HumanMessage

from agent.graph import build_agent
from agent.state import AgentState
from config.settings import OPENAI_API_KEY


def run_turn(agent, state: AgentState, user_input: str) -> tuple[str, AgentState]:
    """Run a single conversation turn. Returns (response_text, updated_state)."""
    updated = agent.invoke({
        **state,
        "messages": state["messages"] + [HumanMessage(content=user_input)],
    })
    last_msg = updated["messages"][-1]
    return last_msg.content, updated


def initial_state() -> AgentState:
    return AgentState(
        messages=[],
        intent="",
        lead_info={},
        lead_captured=False,
    )


def interactive_mode(agent):
    print("\n🎬  AutoStream AI Assistant (powered by Inflx)")
    print("Type your message and press Enter. Type 'exit' to quit.\n")

    state = initial_state()

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        print()
        response, state = run_turn(agent, state, user_input)
        print(f"Assistant: {response}\n")

        if state.get("lead_captured"):
            print("✅  Lead successfully captured. Session complete.\n")


def main():
    if not OPENAI_API_KEY:
        print("ERROR: OPENAI_API_KEY environment variable is not set.")
        sys.exit(1)

    print("Loading agent...")
    agent = build_agent()
    print("Agent ready.\n")

    interactive_mode(agent)


if __name__ == "__main__":
    main()