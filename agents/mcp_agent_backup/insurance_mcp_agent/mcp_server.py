import json
import logging
import os

from typing import Any, Dict, List

app = FastAPI()

from dotenv import load_dotenv

from tools.vector_db_tool import VectorDBTool
from tools.claims_api_tool import ClaimsAPITool
from tools.metadata_filter_tool import MetadataFilterTool

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

logger = logging.getLogger("mcp_server")


class MCPServer:

    def __init__(self):

        self._tools: Dict[str, Any] = {}

        self._register_all_tools()

        logger.info(
            f"MCPServer initialised with {len(self._tools)} tools"
        )

    def _register_all_tools(self):

        tools_to_register = [
            VectorDBTool(),
            ClaimsAPITool(),
            MetadataFilterTool(),
        ]

        for tool in tools_to_register:
            self.register_tool(tool)

    def register_tool(self, tool_instance: Any) -> None:

        name = tool_instance.name

        self._tools[name] = tool_instance

        logger.info(f"Registered tool: {name}")

    def list_tools(self) -> List[Dict]:

        return [tool.schema for tool in self._tools.values()]

    def call_tool(self, tool_name: str, arguments: Dict) -> str:

        if tool_name not in self._tools:

            error = {
                "error": f"Tool not found: {tool_name}",
                "available": list(self._tools.keys()),
            }

            logger.error(error["error"])

            return json.dumps(error)

        logger.info(
            f"Dispatching: {tool_name} | args: {arguments}"
        )

        try:

            result = self._tools[tool_name].run(**arguments)

            logger.info(
                f"Tool result: {str(result)[:120]}..."
            )

            return json.dumps(result, default=str)

        except Exception as e:

            logger.exception(f"Tool {tool_name} raised: {e}")

            return json.dumps({"error": str(e)})