import logging
import time

from typing import Any, Dict, List, Optional

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

logger = logging.getLogger("capstone.agent")


class CapstoneMonitoringCallback(
    BaseCallbackHandler
):

    def __init__(self, session_id: str):

        self.session_id = session_id
        self.llm_start_ts: Optional[float] = None

        self.tool_calls = 0
        self.llm_calls = 0
        self.total_tokens = 0

    def on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: List[str],
        **kwargs
    ):

        self.llm_start_ts = time.perf_counter()
        self.llm_calls += 1

        logger.info(
            f"[{self.session_id}] "
            f"LLM call started"
        )

    def on_llm_end(
        self,
        response: LLMResult,
        **kwargs
    ):

        latency_ms = 0.0

        if self.llm_start_ts:
            latency_ms = (
                time.perf_counter()
                - self.llm_start_ts
            ) * 1000

        logger.info(
            f"[{self.session_id}] "
            f"LLM completed in "
            f"{latency_ms:.1f} ms"
        )

    def on_tool_start(
        self,
        serialized,
        input_str,
        **kwargs
    ):

        self.tool_calls += 1

        logger.info(
            f"[{self.session_id}] "
            f"Tool started: {input_str}"
        )

    def on_tool_end(
        self,
        output,
        **kwargs
    ):

        logger.info(
            f"[{self.session_id}] "
            f"Tool output: {output}"
        )