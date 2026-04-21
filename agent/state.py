from typing import Annotated, Optional
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
import operator


class LeadInfo(TypedDict, total=False):
    name: Optional[str]
    email: Optional[str]
    platform: Optional[str]


class AgentState(TypedDict):
    # Full conversation history — persisted across all turns
    messages: Annotated[list[BaseMessage], operator.add]
    # Intent of the latest user turn
    intent: str
    # Incrementally collected lead fields
    lead_info: LeadInfo
    # Whether the lead has been successfully captured
    lead_captured: bool
    # RAG context retrieved based on the latest intent
    _rag_context: str