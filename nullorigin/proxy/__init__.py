"""
NullOrigin reverse-proxy subsystem.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

from .server import app, get_config, set_config

__all__ = ["app", "set_config", "get_config"]
