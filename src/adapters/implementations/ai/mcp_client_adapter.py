"""MCP Client Adapter - Real MCP Protocol Implementation.

This adapter implements the Model Context Protocol (MCP) standard as specified at:
https://modelcontextprotocol.io/specification/2025-03-26

MCP uses JSON-RPC 2.0 over stdio transport for communication between clients and servers.
"""

import asyncio
import json
import logging
import os
import uuid
from typing import Dict, Any, List, Optional, Callable
from datetime import datetime
from dataclasses import dataclass, field
from enum import Enum

from adapters.base_adapter import BaseAdapter
from core.ssrf import SSRFError
from adapters.models import (
    AdapterCapability,
    AdapterConfig,
    AdapterResponse as AdapterResult,
    AdapterCategory
)
from core.error_refs import log_failure

logger = logging.getLogger(__name__)


class MCPTransportType(str, Enum):
    """MCP transport types per specification."""
    STDIO = "stdio"
    HTTP_SSE = "http_sse"


@dataclass
class MCPServerConfig:
    """MCP server configuration per MCP standard.

    Real MCP servers are configured with:
    - command: The executable to run (e.g., "npx", "python", "node")
    - args: Arguments to pass to the command
    - env: Environment variables for the subprocess

    NOT with HTTP URLs - that's not MCP standard.
    """
    name: str
    command: str
    args: List[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    transport: MCPTransportType = MCPTransportType.STDIO
    # HTTP transport config (for remote servers using SSE)
    url: Optional[str] = None
    headers: Optional[Dict[str, str]] = None


# What a stdio MCP server process inherits from this service. Enough for the
# usual launchers to resolve interpreters, a home directory and a temp dir.
_CHILD_ENV_ALLOWLIST = frozenset({"PATH", "HOME", "LANG", "LC_ALL", "TMPDIR"})


@dataclass
class MCPTool:
    """MCP tool definition per specification."""
    name: str
    description: str
    input_schema: Dict[str, Any]
    server_name: str


@dataclass
class MCPResource:
    """MCP resource definition per specification."""
    uri: str
    name: str
    description: Optional[str] = None
    mime_type: Optional[str] = None


@dataclass
class MCPServerCapabilities:
    """Server capabilities returned during initialization."""
    tools: bool = False
    tools_list_changed: bool = False
    resources: bool = False
    resources_list_changed: bool = False
    resources_subscribe: bool = False
    prompts: bool = False
    prompts_list_changed: bool = False
    logging: bool = False


class MCPConnection:
    """Manages a single MCP server connection using stdio transport.

    This implements the MCP protocol over stdin/stdout as specified in:
    https://modelcontextprotocol.io/docs/concepts/transports

    Messages are JSON-RPC 2.0 delimited by newlines.
    """

    def __init__(self, config: MCPServerConfig):
        self.config = config
        self.process: Optional[asyncio.subprocess.Process] = None
        self.initialized = False
        self.server_info: Dict[str, Any] = {}
        self.capabilities = MCPServerCapabilities()
        self.tools: List[MCPTool] = []
        self.resources: List[MCPResource] = []
        self._request_id = 0
        self._pending_requests: Dict[int, asyncio.Future] = {}
        self._read_task: Optional[asyncio.Task] = None
        self._protocol_version = "2025-03-26"

    def _next_request_id(self) -> int:
        """Generate next JSON-RPC request ID."""
        self._request_id += 1
        return self._request_id

    async def connect(self) -> bool:
        """Start the MCP server subprocess and initialize connection.

        Per MCP spec:
        1. Spawn the server process
        2. Send initialize request
        3. Wait for initialize response with capabilities
        4. Send initialized notification
        """
        try:
            if self.config.transport == MCPTransportType.STDIO:
                return await self._connect_stdio()
            elif self.config.transport == MCPTransportType.HTTP_SSE:
                return await self._connect_http_sse()
            else:
                logger.error(f"Unknown transport type: {self.config.transport}")
                return False
        except SSRFError:
            # A refused destination is a reason, not a failed handshake.
            raise
        except Exception as e:
            log_failure(logger, f"connect to MCP server {self.config.name}", e)
            return False

    async def _connect_stdio(self) -> bool:
        """Connect using stdio transport."""
        # Prepare environment. The child gets a minimal, explicit environment
        # plus whatever the server row configures — never the platform's own
        # process environment, which holds the database URL, the JWT signing
        # key and every provider credential the service was started with.
        env = {k: v for k, v in os.environ.items() if k in _CHILD_ENV_ALLOWLIST}
        env.update(self.config.env)

        # Build command
        cmd = [self.config.command] + self.config.args
        logger.info(f"Starting MCP server {self.config.name}: {' '.join(cmd)}")

        try:
            # Start the subprocess
            self.process = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env
            )

            # Start reading responses in background
            self._read_task = asyncio.create_task(self._read_responses())

            # Perform initialization handshake
            success = await self._initialize()
            if success:
                logger.info(f"MCP server {self.config.name} initialized successfully")
                self.initialized = True

                # Fetch available tools if server supports them
                if self.capabilities.tools:
                    await self._fetch_tools()

                # Fetch resources if server supports them
                if self.capabilities.resources:
                    await self._fetch_resources()

            return success

        except FileNotFoundError:
            logger.error(f"MCP server command not found: {self.config.command}")
            return False
        except Exception as e:
            log_failure(logger, f"start MCP server {self.config.name}", e)
            return False

    async def _connect_http_sse(self) -> bool:
        """Connect using HTTP with SSE transport (Streamable HTTP per MCP 2025-03-26).

        The client POSTs JSON-RPC requests to the server URL and receives
        responses. For server-initiated messages, the client opens an SSE
        stream via GET on the same endpoint.
        """
        import httpx

        if not self.config.url:
            logger.error(f"HTTP/SSE transport requires a URL for server {self.config.name}")
            return False

        # The url reaches here from a stored row or a node parameter, so it is
        # validated before the connection and the client is pinned to the
        # address that was checked (a DNS answer can change in between).
        import asyncio as _asyncio

        from core.ssrf import pin_outbound_client, validate_outbound_url

        await _asyncio.to_thread(validate_outbound_url, self.config.url)

        self._http_client = pin_outbound_client(httpx.AsyncClient(
            timeout=30.0,
            headers=self.config.headers or {},
        ))
        self._http_url = self.config.url.rstrip("/")

        # Perform initialization handshake over HTTP
        success = await self._initialize_http()
        if success:
            logger.info(f"MCP server {self.config.name} initialized via HTTP/SSE")
            self.initialized = True

            if self.capabilities.tools:
                await self._fetch_tools_http()
            if self.capabilities.resources:
                await self._fetch_resources_http()
        else:
            # Clean up HTTP client on failed initialization
            await self._http_client.aclose()
            self._http_client = None

        return success

    async def _initialize_http(self) -> bool:
        """Perform MCP initialization handshake over HTTP."""
        init_request = {
            "jsonrpc": "2.0",
            "id": self._next_request_id(),
            "method": "initialize",
            "params": {
                "protocolVersion": self._protocol_version,
                "capabilities": {
                    "roots": {"listChanged": True},
                    "sampling": {}
                },
                "clientInfo": {
                    "name": "AICtrlNet",
                    "version": "1.0.0"
                }
            }
        }

        try:
            response = await self._http_request(init_request)

            if "error" in response:
                logger.error(f"HTTP initialize error: {response['error']}")
                return False

            result = response.get("result", {})
            self.server_info = result.get("serverInfo", {})

            caps = result.get("capabilities", {})
            if "tools" in caps:
                self.capabilities.tools = True
                self.capabilities.tools_list_changed = caps["tools"].get("listChanged", False)
            if "resources" in caps:
                self.capabilities.resources = True
                self.capabilities.resources_list_changed = caps["resources"].get("listChanged", False)
                self.capabilities.resources_subscribe = caps["resources"].get("subscribe", False)
            if "prompts" in caps:
                self.capabilities.prompts = True
                self.capabilities.prompts_list_changed = caps["prompts"].get("listChanged", False)
            if "logging" in caps:
                self.capabilities.logging = True

            # Send initialized notification
            await self._http_request({
                "jsonrpc": "2.0",
                "method": "notifications/initialized"
            }, expect_response=False)

            return True

        except Exception as e:
            log_failure(logger, f"HTTP initialize for {self.config.name}", e)
            return False

    async def _http_request(
        self, request: Dict[str, Any], expect_response: bool = True
    ) -> Dict[str, Any]:
        """Send a JSON-RPC request over HTTP POST."""
        resp = await self._http_client.post(
            self._http_url,
            json=request,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        resp.raise_for_status()

        if not expect_response:
            return {}

        return resp.json()

    async def _fetch_tools_http(self) -> None:
        """Fetch tools from the server over HTTP."""
        request = {
            "jsonrpc": "2.0",
            "id": self._next_request_id(),
            "method": "tools/list",
            "params": {}
        }
        try:
            response = await self._http_request(request)
            if "error" in response:
                logger.warning(f"Failed to list tools via HTTP: {response['error']}")
                return
            result = response.get("result", {})
            self.tools = [
                MCPTool(
                    name=t["name"],
                    description=t.get("description", ""),
                    input_schema=t.get("inputSchema", {}),
                    server_name=self.config.name,
                )
                for t in result.get("tools", [])
            ]
            logger.info(f"Loaded {len(self.tools)} tools from {self.config.name} via HTTP")
        except Exception as e:
            log_failure(logger, f"fetch tools via HTTP from {self.config.name}", e, logging.WARNING)

    async def _fetch_resources_http(self) -> None:
        """Fetch resources from the server over HTTP."""
        request = {
            "jsonrpc": "2.0",
            "id": self._next_request_id(),
            "method": "resources/list",
            "params": {}
        }
        try:
            response = await self._http_request(request)
            if "error" in response:
                logger.warning(f"Failed to list resources via HTTP: {response['error']}")
                return
            result = response.get("result", {})
            self.resources = [
                MCPResource(
                    uri=r["uri"],
                    name=r["name"],
                    description=r.get("description"),
                    mime_type=r.get("mimeType"),
                )
                for r in result.get("resources", [])
            ]
            logger.info(f"Loaded {len(self.resources)} resources from {self.config.name} via HTTP")
        except Exception as e:
            log_failure(logger, f"fetch resources via HTTP from {self.config.name}", e, logging.WARNING)

    async def _initialize(self) -> bool:
        """Perform MCP initialization handshake.

        Per MCP spec (https://modelcontextprotocol.io/specification/2025-03-26/basic/lifecycle):
        1. Client sends initialize request with capabilities and client info
        2. Server responds with its capabilities and server info
        3. Client sends initialized notification
        """
        # Send initialize request
        init_request = {
            "jsonrpc": "2.0",
            "id": self._next_request_id(),
            "method": "initialize",
            "params": {
                "protocolVersion": self._protocol_version,
                "capabilities": {
                    "roots": {"listChanged": True},
                    "sampling": {}
                },
                "clientInfo": {
                    "name": "AICtrlNet",
                    "version": "1.0.0"
                }
            }
        }

        try:
            response = await self._send_request(init_request, timeout=30.0)

            if "error" in response:
                logger.error(f"Initialize error: {response['error']}")
                return False

            result = response.get("result", {})

            # Parse server info
            self.server_info = result.get("serverInfo", {})

            # Parse capabilities
            caps = result.get("capabilities", {})
            if "tools" in caps:
                self.capabilities.tools = True
                self.capabilities.tools_list_changed = caps["tools"].get("listChanged", False)
            if "resources" in caps:
                self.capabilities.resources = True
                self.capabilities.resources_list_changed = caps["resources"].get("listChanged", False)
                self.capabilities.resources_subscribe = caps["resources"].get("subscribe", False)
            if "prompts" in caps:
                self.capabilities.prompts = True
                self.capabilities.prompts_list_changed = caps["prompts"].get("listChanged", False)
            if "logging" in caps:
                self.capabilities.logging = True

            # Send initialized notification (no response expected)
            await self._send_notification({
                "jsonrpc": "2.0",
                "method": "notifications/initialized"
            })

            return True

        except asyncio.TimeoutError:
            logger.error(f"Timeout waiting for initialize response from {self.config.name}")
            return False
        except Exception as e:
            log_failure(logger, f"Initialize for {self.config.name}", e)
            return False

    async def _fetch_tools(self) -> None:
        """Fetch available tools from the server.

        Per MCP spec (https://modelcontextprotocol.io/specification/2025-03-26/server/tools):
        - Send tools/list request
        - Response contains array of tool definitions
        """
        request = {
            "jsonrpc": "2.0",
            "id": self._next_request_id(),
            "method": "tools/list",
            "params": {}
        }

        try:
            response = await self._send_request(request, timeout=30.0)

            if "error" in response:
                logger.warning(f"Failed to list tools: {response['error']}")
                return

            result = response.get("result", {})
            tools_data = result.get("tools", [])

            self.tools = []
            for tool in tools_data:
                self.tools.append(MCPTool(
                    name=tool["name"],
                    description=tool.get("description", ""),
                    input_schema=tool.get("inputSchema", {}),
                    server_name=self.config.name
                ))

            logger.info(f"Loaded {len(self.tools)} tools from {self.config.name}")

        except Exception as e:
            log_failure(logger, f"fetch tools from {self.config.name}", e, logging.WARNING)

    async def _fetch_resources(self) -> None:
        """Fetch available resources from the server."""
        request = {
            "jsonrpc": "2.0",
            "id": self._next_request_id(),
            "method": "resources/list",
            "params": {}
        }

        try:
            response = await self._send_request(request, timeout=30.0)

            if "error" in response:
                logger.warning(f"Failed to list resources: {response['error']}")
                return

            result = response.get("result", {})
            resources_data = result.get("resources", [])

            self.resources = []
            for resource in resources_data:
                self.resources.append(MCPResource(
                    uri=resource["uri"],
                    name=resource["name"],
                    description=resource.get("description"),
                    mime_type=resource.get("mimeType")
                ))

            logger.info(f"Loaded {len(self.resources)} resources from {self.config.name}")

        except Exception as e:
            log_failure(logger, f"fetch resources from {self.config.name}", e, logging.WARNING)

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Call a tool on the MCP server.

        Per MCP spec:
        - Send tools/call request with name and arguments
        - Response contains content array (text, image, audio, or resource)
        - isError flag indicates tool execution error vs protocol error
        """
        if not self.initialized:
            return {"error": "Connection not initialized"}

        request = {
            "jsonrpc": "2.0",
            "id": self._next_request_id(),
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": arguments
            }
        }

        try:
            if self.config.transport == MCPTransportType.HTTP_SSE:
                response = await self._http_request(request)
            else:
                response = await self._send_request(request, timeout=120.0)

            if "error" in response:
                return {"error": response["error"]}

            result = response.get("result", {})
            return {
                "content": result.get("content", []),
                "isError": result.get("isError", False)
            }

        except asyncio.TimeoutError:
            return {"error": f"Timeout calling tool {tool_name}"}
        except Exception as e:
            return {"error": str(e)}

    async def read_resource(self, uri: str) -> Dict[str, Any]:
        """Read a resource from the MCP server."""
        if not self.initialized:
            return {"error": "Connection not initialized"}

        request = {
            "jsonrpc": "2.0",
            "id": self._next_request_id(),
            "method": "resources/read",
            "params": {"uri": uri}
        }

        try:
            if self.config.transport == MCPTransportType.HTTP_SSE:
                response = await self._http_request(request)
            else:
                response = await self._send_request(request, timeout=60.0)

            if "error" in response:
                return {"error": response["error"]}

            return response.get("result", {})

        except Exception as e:
            return {"error": str(e)}

    async def _send_request(self, request: Dict[str, Any], timeout: float = 30.0) -> Dict[str, Any]:
        """Send a JSON-RPC request and wait for response."""
        if not self.process or not self.process.stdin:
            raise RuntimeError("Process not running")

        request_id = request.get("id")
        if request_id is None:
            raise ValueError("Request must have an id")

        # Create future for response
        future: asyncio.Future = asyncio.get_event_loop().create_future()
        self._pending_requests[request_id] = future

        try:
            # Send request (newline-delimited JSON per MCP spec)
            message = json.dumps(request) + "\n"
            self.process.stdin.write(message.encode())
            await self.process.stdin.drain()

            # Wait for response
            response = await asyncio.wait_for(future, timeout=timeout)
            return response

        finally:
            self._pending_requests.pop(request_id, None)

    async def _send_notification(self, notification: Dict[str, Any]) -> None:
        """Send a JSON-RPC notification (no response expected)."""
        if not self.process or not self.process.stdin:
            raise RuntimeError("Process not running")

        message = json.dumps(notification) + "\n"
        self.process.stdin.write(message.encode())
        await self.process.stdin.drain()

    async def _read_responses(self) -> None:
        """Background task to read responses from the server."""
        if not self.process or not self.process.stdout:
            return

        try:
            while True:
                line = await self.process.stdout.readline()
                if not line:
                    break

                try:
                    message = json.loads(line.decode().strip())
                    await self._handle_message(message)
                except json.JSONDecodeError as e:
                    log_failure(logger, "parsing JSON from server", e, logging.WARNING)

        except asyncio.CancelledError:
            raise
        except Exception as e:
            log_failure(logger, "reading from MCP server", e)
        finally:
            self._fail_pending_requests(
                RuntimeError(
                    f"MCP server {self.config.name} closed the connection "
                    "before responding (process exited or stdout closed)"
                )
            )

    def _fail_pending_requests(self, exc: BaseException) -> None:
        """Fail all in-flight requests: no response can ever arrive once the
        server's stdout is closed, so waiting out the request timeout only
        stalls the caller."""
        for future in self._pending_requests.values():
            if not future.done():
                future.set_exception(exc)

    async def _handle_message(self, message: Dict[str, Any]) -> None:
        """Handle an incoming JSON-RPC message."""
        # Check if it's a response to a pending request
        if "id" in message and message["id"] in self._pending_requests:
            future = self._pending_requests[message["id"]]
            if not future.done():
                future.set_result(message)

        # Handle notifications from server
        elif "method" in message and "id" not in message:
            method = message["method"]
            if method == "notifications/tools/list_changed":
                # Refresh tools list
                await self._fetch_tools()
            elif method == "notifications/resources/list_changed":
                # Refresh resources list
                await self._fetch_resources()
            else:
                logger.debug(f"Received notification: {method}")

    async def disconnect(self) -> None:
        """Disconnect from the MCP server."""
        # Close HTTP client if using HTTP/SSE transport
        if hasattr(self, '_http_client') and self._http_client:
            await self._http_client.aclose()
            self._http_client = None

        if self._read_task:
            self._read_task.cancel()
            try:
                await self._read_task
            except asyncio.CancelledError:
                pass

        if self.process:
            try:
                self.process.terminate()
                await asyncio.wait_for(self.process.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                self.process.kill()
            except Exception:
                pass

        self.process = None
        self.initialized = False
        logger.info(f"Disconnected from MCP server {self.config.name}")


class MCPClientAdapter(BaseAdapter):
    """Adapter for connecting to MCP servers using the standard MCP protocol.

    This is a REAL implementation of the Model Context Protocol as specified at:
    https://modelcontextprotocol.io/specification/2025-03-26

    MCP uses:
    - stdio transport (subprocess with stdin/stdout communication)
    - JSON-RPC 2.0 message format
    - Proper initialization handshake with capability negotiation
    - Tool discovery and execution per specification
    """

    def __init__(self, config: AdapterConfig):
        super().__init__(config)
        self.connections: Dict[str, MCPConnection] = {}
        self.initialized = False

    @property
    def adapter_type(self) -> AdapterCategory:
        return AdapterCategory.AI

    async def initialize(self) -> None:
        """Initialize the adapter."""
        self.initialized = True
        logger.info("MCP Client adapter initialized (MCP Standard compliant)")

    def get_capabilities(self) -> List[AdapterCapability]:
        """Get adapter capabilities."""
        return [
            AdapterCapability(
                name="mcp.list_tools", idempotent=True,
                description="List available tools from connected MCP servers",
                parameters={}
            ),
            AdapterCapability(
                name="mcp.call_tool",
                description="Call a tool on an MCP server",
                parameters={
                    "server_name": "string",
                    "tool_name": "string",
                    "arguments": "object"
                }
            ),
            AdapterCapability(
                name="mcp.list_resources", idempotent=True,
                description="List available resources from MCP servers",
                parameters={}
            ),
            AdapterCapability(
                name="mcp.read_resource", idempotent=True,
                description="Read a resource from an MCP server",
                parameters={
                    "server_name": "string",
                    "uri": "string"
                }
            )
        ]

    async def connect_server(self, config: MCPServerConfig) -> bool:
        """Connect to an MCP server.

        Args:
            config: Server configuration with command, args, env

        Returns:
            True if connection successful, False otherwise
        """
        if config.name in self.connections:
            logger.warning(f"Server {config.name} already connected")
            return True

        connection = MCPConnection(config)
        success = await connection.connect()

        if success:
            self.connections[config.name] = connection
            return True
        return False

    async def disconnect_server(self, server_name: str) -> bool:
        """Disconnect from an MCP server."""
        if server_name not in self.connections:
            return False

        connection = self.connections.pop(server_name)
        await connection.disconnect()
        return True

    def get_all_tools(self) -> List[MCPTool]:
        """Get all tools from all connected servers."""
        tools = []
        for connection in self.connections.values():
            tools.extend(connection.tools)
        return tools

    def get_tools_for_server(self, server_name: str) -> List[MCPTool]:
        """Get tools from a specific server."""
        if server_name not in self.connections:
            return []
        return self.connections[server_name].tools

    async def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Call a tool on a specific MCP server."""
        if server_name not in self.connections:
            return {"error": f"Server {server_name} not connected"}

        return await self.connections[server_name].call_tool(tool_name, arguments)

    async def execute(self, task: Dict[str, Any], config: Optional[Dict[str, Any]] = None) -> AdapterResult:
        """Execute a task through the MCP adapter."""
        start_time = datetime.utcnow()
        request_id = task.get("request_id", str(uuid.uuid4()))

        try:
            operation = task.get("operation", "list_tools")

            if operation == "connect":
                # Starting a stdio server runs a command on the platform host,
                # so it is an administrator action taken through the MCP server
                # API, which knows who is asking. This generic entry point has
                # no caller context, so it does not start processes.
                raise ValueError(
                    "stdio MCP servers are started through the MCP server API "
                    "(POST /api/v1/mcp/servers), not through adapter execute()"
                )

            elif operation == "disconnect":
                server_name = task.get("server_name")
                success = await self.disconnect_server(server_name) if server_name else False

                duration = (datetime.utcnow() - start_time).total_seconds() * 1000
                return AdapterResult(
                    request_id=request_id,
                    capability="mcp.disconnect",
                    status="success" if success else "error",
                    data={"disconnected": success},
                    duration_ms=duration,
                    tokens_used=0
                )

            elif operation == "list_tools":
                server_name = task.get("server_name")
                if server_name:
                    tools = self.get_tools_for_server(server_name)
                else:
                    tools = self.get_all_tools()

                duration = (datetime.utcnow() - start_time).total_seconds() * 1000
                return AdapterResult(
                    request_id=request_id,
                    capability="mcp.list_tools",
                    status="success",
                    data={
                        "tools": [
                            {
                                "name": t.name,
                                "description": t.description,
                                "input_schema": t.input_schema,
                                "server_name": t.server_name
                            }
                            for t in tools
                        ],
                        "total": len(tools)
                    },
                    duration_ms=duration,
                    tokens_used=0
                )

            elif operation == "call_tool":
                server_name = task.get("server_name")
                tool_name = task.get("tool_name")
                arguments = task.get("arguments", {})

                if not server_name or not tool_name:
                    return AdapterResult(
                        request_id=request_id,
                        capability="mcp.call_tool",
                        status="error",
                        data={"error": "server_name and tool_name required"},
                        duration_ms=0,
                        tokens_used=0
                    )

                result = await self.call_tool(server_name, tool_name, arguments)

                duration = (datetime.utcnow() - start_time).total_seconds() * 1000
                return AdapterResult(
                    request_id=request_id,
                    capability="mcp.call_tool",
                    status="error" if "error" in result else "success",
                    data=result,
                    duration_ms=duration,
                    tokens_used=0
                )

            else:
                return AdapterResult(
                    request_id=request_id,
                    capability=f"mcp.{operation}",
                    status="error",
                    data={"error": f"Unknown operation: {operation}"},
                    duration_ms=0,
                    tokens_used=0
                )

        except Exception as e:
            log_failure(logger, "MCP adapter", e)
            duration = (datetime.utcnow() - start_time).total_seconds() * 1000
            return AdapterResult(
                request_id=request_id,
                capability="mcp.error",
                status="error",
                data={"error": str(e)},
                duration_ms=duration,
                tokens_used=0
            )

    async def health_check(self) -> Dict[str, Any]:
        """Check adapter health."""
        servers_status = {}
        for name, conn in self.connections.items():
            servers_status[name] = {
                "initialized": conn.initialized,
                "tools_count": len(conn.tools),
                "resources_count": len(conn.resources),
                "server_info": conn.server_info
            }

        return {
            "status": "healthy",
            "connected_servers": len(self.connections),
            "servers": servers_status,
            "protocol_compliant": True,
            "transport": "stdio"
        }

    async def shutdown(self) -> None:
        """Shutdown adapter and cleanup all connections."""
        for server_name in list(self.connections.keys()):
            await self.disconnect_server(server_name)

        await super().shutdown()
        logger.info("MCP Client adapter shutdown complete")
