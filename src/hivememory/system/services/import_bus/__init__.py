"""外部交互的输入校验、标识、会话串行控制与观测。"""

from hivememory.system.services.import_bus.errors import (
    ImportBusUnavailableError,
    ImportUnavailableReason,
    is_recoverable_gateway_error,
)
from hivememory.system.services.import_bus.events import ImportBusEventEmitter
from hivememory.system.services.import_bus.ingestor import ImportBusIngestor
from hivememory.system.services.import_bus.models import (
    IMPORT_INTERACTION_PREFIX,
    ImportConversationKey,
    ImportedEventKind,
    ImportedRecentTurn,
    ImportedTurn,
    ImportedTurnEvent,
    InFlightTurn,
    derive_import_interaction_id,
)

__all__ = [
    "IMPORT_INTERACTION_PREFIX",
    "ImportBusEventEmitter",
    "ImportBusIngestor",
    "ImportBusUnavailableError",
    "ImportConversationKey",
    "ImportUnavailableReason",
    "ImportedEventKind",
    "ImportedRecentTurn",
    "ImportedTurn",
    "ImportedTurnEvent",
    "InFlightTurn",
    "derive_import_interaction_id",
    "is_recoverable_gateway_error",
]
