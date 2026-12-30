"""Security controls for the FastMCP tool server:
- Constant-time Bearer/OAuth2 token validation
- Strict outbound SSRF host allowlist (https://api.github.com only)
- Response byte-size cap enforcement
"""

from __future__ import annotations

import hmac
import ipaddress
import os
from urllib.parse import urlparse

from mcp_server.resilience import ToolError

ALLOWED_OUTBOUND_HOSTS: frozenset[str] = frozenset({"api.github.com"})
MAX_TOOL_RESPONSE_BYTES = 65_536
INTERNAL_DEV_TOKEN = "internal-mcp-read-only-token"  # noqa: S105


def get_expected_mcp_token() -> str:
    """Resolve the configured MCP Bearer token (from env or local in-process default)."""
    return os.environ.get("MCP_AUTH_TOKEN", INTERNAL_DEV_TOKEN)


def validate_bearer_token(
    authorization_header: str | None,
    *,
    expected_token: str | None = None,
    tool_name: str = "mcp_gateway",
) -> ToolError | None:
    """Validate ``Authorization: Bearer <token>`` using constant-time comparison."""
    target = expected_token if expected_token is not None else get_expected_mcp_token()
    if not authorization_header or not authorization_header.startswith("Bearer "):
        return ToolError(
            code="AUTH_ERROR",
            message="Missing or malformed Bearer authorization token.",
            retryable=False,
            tool_name=tool_name,
        )
    provided = authorization_header[7:].strip()
    if not provided or not hmac.compare_digest(provided, target):
        return ToolError(
            code="AUTH_ERROR",
            message="Invalid MCP Bearer authorization token.",
            retryable=False,
            tool_name=tool_name,
        )
    return None


def validate_outbound_url(
    url: str,
    *,
    allowed_hosts: frozenset[str] = ALLOWED_OUTBOUND_HOSTS,
    tool_name: str = "fetch_github_driver_issues",
) -> ToolError | None:
    """Block SSRF attempts by enforcing HTTPS, strict host allowlist, and no IP literals."""
    parsed = urlparse(url)
    if parsed.scheme.lower() != "https":
        return ToolError(
            code="SSRF_BLOCKED",
            message=f"Blocked non-HTTPS scheme '{parsed.scheme}'. Only https:// is permitted.",
            retryable=False,
            tool_name=tool_name,
        )
    if parsed.username or parsed.password:
        return ToolError(
            code="SSRF_BLOCKED",
            message="Blocked URL containing embedded credentials.",
            retryable=False,
            tool_name=tool_name,
        )
    hostname = (parsed.hostname or "").lower().rstrip(".")
    if not hostname:
        return ToolError(
            code="SSRF_BLOCKED",
            message="Blocked outbound URL with empty hostname.",
            retryable=False,
            tool_name=tool_name,
        )
    # Block literal IP addresses (loopback, link-local metadata 169.254.169.254, RFC1918, etc.)
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        pass
    else:
        return ToolError(
            code="SSRF_BLOCKED",
            message=f"Blocked direct IP address target '{hostname}'.",
            retryable=False,
            tool_name=tool_name,
        )
    if ".." in parsed.path or "\\" in parsed.path:
        return ToolError(
            code="SSRF_BLOCKED",
            message="Blocked path traversal sequence in outbound URL.",
            retryable=False,
            tool_name=tool_name,
        )
    if parsed.port is not None and parsed.port != 443:
        return ToolError(
            code="SSRF_BLOCKED",
            message=f"Blocked non-standard port {parsed.port}.",
            retryable=False,
            tool_name=tool_name,
        )
    if hostname not in allowed_hosts:
        return ToolError(
            code="SSRF_BLOCKED",
            message=f"Host '{hostname}' is not in the outbound allowlist {sorted(allowed_hosts)}.",
            retryable=False,
            tool_name=tool_name,
        )
    return None


def enforce_response_size_cap(
    payload_bytes: bytes,
    *,
    max_bytes: int = MAX_TOOL_RESPONSE_BYTES,
    tool_name: str = "mcp_tool",
) -> ToolError | None:
    """Reject oversized upstream responses before JSON parsing."""
    if len(payload_bytes) > max_bytes:
        return ToolError(
            code="PAYLOAD_TOO_LARGE",
            message=(
                f"Tool '{tool_name}' response exceeded {max_bytes} byte cap "
                f"(received {len(payload_bytes)} bytes)."
            ),
            retryable=False,
            tool_name=tool_name,
            details={"bytes_received": len(payload_bytes), "max_bytes": max_bytes},
        )
    return None
