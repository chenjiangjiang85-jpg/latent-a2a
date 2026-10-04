"""latent-a2a: A2A-style agent task protocol with a hidden-state (latent) channel.

Agents exchange tasks as JSON-RPC over HTTP. Instead of serializing messages
into text tokens, a sender may attach the *last-layer hidden states* of its
generated draft as a `latent` message part; the receiver applies a fitted
bridge (orthogonal Procrustes / ridge, frozen models) to translate the sender's
representation space into its own input-embedding space and injects the result
as a continuous prefix. Text parts remain supported as fallback/auditable path.
"""

__version__ = "0.1.0"

from .bridge import Bridge, fit_orthogonal, fit_ridge, align_pairs
from .wire import pack_latent, unpack_latent, LATENT_TYPE, TEXT_TYPE
from .agent import LatentAgent, pick_device
from .transport import make_agent_server
from .directory import make_directory_server, Directory
