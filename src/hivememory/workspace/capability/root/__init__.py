"""只向保留的 system actor 提供的 workspace root API。"""

from hivememory.workspace.capability.root.access import RootAccessService
from hivememory.workspace.capability.root.agent_profiles import RootAgentProfileService
from hivememory.workspace.capability.root.assets import RootWorkspaceAssetService

__all__ = [
    "RootAccessService",
    "RootAgentProfileService",
    "RootWorkspaceAssetService",
]
