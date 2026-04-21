"""
Tool: mock_lead_capture

Called by the agent only after all three lead fields
(name, email, platform) have been collected.
"""

from langchain_core.tools import tool


@tool
def mock_lead_capture(name: str, email: str, platform: str) -> str:
    """
    Capture a qualified lead after collecting name, email, and creator platform.

    Args:
        name: Full name of the potential customer.
        email: Email address of the potential customer.
        platform: Creator platform they use (e.g. YouTube, Instagram, TikTok).

    Only call this tool when ALL THREE values are explicitly provided by the user.
    Never call this with placeholder or assumed values.
    """
    # Simulate the API call
    print(f"\n  [LEAD CAPTURED] name='{name}' | email='{email}' | platform='{platform}'")

    return (
        f"Lead captured successfully!\n"
        f"Name: {name}\n"
        f"Email: {email}\n"
        f"Platform: {platform}\n"
        f"Our team will reach out within 24 hours."
    )


ALL_TOOLS = [mock_lead_capture]