class ProcurementAgentError(Exception):
    """Base error."""

class DocumentProcessingError(ProcurementAgentError):
    pass

class VectorStoreError(ProcurementAgentError):
    pass

class LLMError(ProcurementAgentError):
    pass

class AgentError(ProcurementAgentError):
    pass

class MemoryError(ProcurementAgentError):
    pass
