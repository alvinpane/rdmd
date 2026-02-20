"""
Async OpenAI API client for DMD2.

Uses the Responses API with httpx.AsyncClient.
Includes built-in retry logic for transient errors.

Also includes CerebrasLLM for fast sub-agent inference.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any, Dict, List, Optional

import httpx

from models import LLMToolCall, LLMToolCallResult, LLMUsage

logger = logging.getLogger(__name__)


class CerebrasLLM:
    """
    Async Cerebras client using standard Chat Completions API.
    
    Cerebras offers ~2000+ tokens/sec inference - ideal for sub-agents.
    Uses OpenAI-compatible API format.
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "llama3.1-8b",
        timeout: float = 60.0,
        temperature: Optional[float] = None,
    ):
        self.api_key = api_key or os.getenv("CEREBRAS_API_KEY")
        if not self.api_key:
            raise RuntimeError("CEREBRAS_API_KEY not set.")
        self.model = model
        self.base_url = "https://api.cerebras.ai/v1"
        self.timeout = timeout
        self.temperature = temperature
    
    def _convert_tool_format(self, tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Convert Responses API tool format to Chat Completions format."""
        converted = []
        for tool in tools:
            if "function" in tool:
                # Already in correct format
                converted.append(tool)
            else:
                # Convert flat format to nested format
                converted.append({
                    "type": "function",
                    "function": {
                        "name": tool.get("name", ""),
                        "description": tool.get("description", ""),
                        "parameters": tool.get("parameters", {}),
                    }
                })
        return converted
    
    async def call_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        tool_choice: str = "auto",
    ) -> LLMToolCallResult:
        """Call Cerebras API with tools."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        
        # Convert tools to Chat Completions format
        converted_tools = self._convert_tool_format(tools)
        
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": converted_tools,
            "parallel_tool_calls": True,
        }
        
        if tool_choice != "auto":
            payload["tool_choice"] = tool_choice
        
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        
        url = f"{self.base_url}/chat/completions"
        
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        
        # Extract response
        choice = data.get("choices", [{}])[0]
        message = choice.get("message", {})
        
        content = message.get("content", "")
        
        # Extract tool calls
        tool_calls = []
        for tc in message.get("tool_calls", []):
            func = tc.get("function", {})
            args = func.get("arguments", "{}")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except:
                    args = {}
            tool_calls.append(LLMToolCall(
                id=tc.get("id", ""),
                name=func.get("name", ""),
                arguments=args,
            ))
        
        # Extract usage
        usage_data = data.get("usage", {})
        usage = LLMUsage(
            prompt_tokens=usage_data.get("prompt_tokens", 0),
            completion_tokens=usage_data.get("completion_tokens", 0),
            total_tokens=usage_data.get("total_tokens", 0),
        ) if usage_data else None
        
        return LLMToolCallResult(content=content, tool_calls=tool_calls, usage=usage)


class LLMTimeoutError(Exception):
    """Raised when LLM call times out."""
    pass


class LLMTransientError(Exception):
    """Raised for transient/retryable API errors."""
    pass


class OpenAIChatModel:
    """
    Async OpenAI client using the Responses API.
    
    Supports both chat-style calls and tool calling.
    Creates a fresh client per request to avoid event loop issues.
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-5.2-codex",
        timeout: float = 180.0,
        temperature: Optional[float] = None,
    ):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY not set.")
        self.model = model
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.timeout = timeout
        self.temperature = temperature
        self._client: Optional[httpx.AsyncClient] = None
        self._client: Optional[httpx.AsyncClient] = None
    
    def _get_client(self) -> httpx.AsyncClient:
        """Get or create async client for current event loop."""
        # Always create a fresh client to avoid event loop issues
        return httpx.AsyncClient(timeout=self.timeout)
    
    async def close(self) -> None:
        """Close the HTTP client (no-op since we create fresh clients)."""
        pass
    
    async def _post(self, payload: Dict[str, Any], max_retries: int = 3) -> Dict[str, Any]:
        """
        Make a POST request to the Responses API with retry logic.
        
        Retries on:
        - Timeouts (ReadTimeout, ConnectTimeout)
        - 5xx server errors
        - Rate limits (429)
        - Connection errors
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/responses"
        
        last_error: Optional[Exception] = None
        
        for attempt in range(max_retries):
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    resp = await client.post(url, headers=headers, json=payload)
                    
                    # Check for retryable HTTP errors
                    if resp.status_code == 429:
                        # Rate limited - wait and retry
                        wait_time = (attempt + 1) * 5
                        logger.warning(f"Rate limited (429), retrying in {wait_time}s (attempt {attempt + 1}/{max_retries})")
                        await asyncio.sleep(wait_time)
                        continue
                    
                    if resp.status_code >= 500:
                        # Server error - wait and retry
                        wait_time = (attempt + 1) * 3
                        logger.warning(f"Server error ({resp.status_code}), retrying in {wait_time}s (attempt {attempt + 1}/{max_retries})")
                        await asyncio.sleep(wait_time)
                        continue
                    
                    try:
                        resp.raise_for_status()
                    except httpx.HTTPStatusError as exc:
                        detail = resp.text.strip()
                        message = f"OpenAI API error {resp.status_code}: {detail}"
                        raise RuntimeError(message) from exc
                    
                    return resp.json()
                    
            except httpx.ReadTimeout as exc:
                last_error = exc
                wait_time = (attempt + 1) * 5
                logger.warning(f"ReadTimeout after {self.timeout}s, retrying in {wait_time}s (attempt {attempt + 1}/{max_retries})")
                if attempt < max_retries - 1:
                    await asyncio.sleep(wait_time)
                    continue
                raise LLMTimeoutError(f"ReadTimeout after {self.timeout}s (exhausted {max_retries} retries)") from exc
                
            except httpx.ConnectTimeout as exc:
                last_error = exc
                wait_time = (attempt + 1) * 3
                logger.warning(f"ConnectTimeout, retrying in {wait_time}s (attempt {attempt + 1}/{max_retries})")
                if attempt < max_retries - 1:
                    await asyncio.sleep(wait_time)
                    continue
                raise LLMTimeoutError(f"ConnectTimeout (exhausted {max_retries} retries)") from exc
                
            except httpx.ConnectError as exc:
                last_error = exc
                wait_time = (attempt + 1) * 3
                logger.warning(f"ConnectError, retrying in {wait_time}s (attempt {attempt + 1}/{max_retries})")
                if attempt < max_retries - 1:
                    await asyncio.sleep(wait_time)
                    continue
                raise LLMTransientError(f"ConnectError (exhausted {max_retries} retries): {exc}") from exc
        
        # Should not reach here, but handle gracefully
        raise LLMTransientError(f"Failed after {max_retries} retries: {last_error}")

    
    def _extract_text(self, response: Dict[str, Any]) -> str:
        """Extract text content from response."""
        for item in response.get("output", []):
            if item.get("type") == "message":
                for content in item.get("content", []):
                    if content.get("type") == "output_text":
                        return content.get("text", "")
        return ""
    
    def _extract_tool_calls(self, response: Dict[str, Any]) -> List[LLMToolCall]:
        """Extract tool calls from response."""
        tool_calls: List[LLMToolCall] = []
        for item in response.get("output", []):
            if item.get("type") == "function_call":
                try:
                    arguments = json.loads(item.get("arguments", "{}"))
                except json.JSONDecodeError:
                    arguments = {}
                tool_calls.append(LLMToolCall(
                    id=item.get("call_id", ""),
                    name=item.get("name", ""),
                    arguments=arguments,
                ))
        return tool_calls
    
    def _extract_usage(self, response: Dict[str, Any]) -> Optional[LLMUsage]:
        """Extract token usage from response (safe - returns None on error)."""
        try:
            usage = response.get("usage", {})
            if usage:
                return LLMUsage(
                    prompt_tokens=usage.get("input_tokens", 0),
                    completion_tokens=usage.get("output_tokens", 0),
                    total_tokens=usage.get("total_tokens", 0) or (
                        usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
                    ),
                )
        except Exception:
            pass  # Never crash on usage extraction
        return None
    
    def _normalize_messages_for_responses(
        self,
        messages: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Normalize messages for the Responses API format.
        
        Converts:
        - role="tool" -> type="function_call_output"
        - assistant with tool_calls -> type="function_call" items
        """
        normalized: List[Dict[str, Any]] = []
        
        for msg in messages:
            role = msg.get("role")
            
            # Convert tool messages to function_call_output
            if role == "tool":
                call_id = msg.get("tool_call_id") or "unknown_call"
                normalized.append({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": msg.get("content", "") or "",
                })
                continue
            
            # Convert assistant messages with tool_calls
            tool_calls = msg.get("tool_calls") or []
            if role == "assistant" and tool_calls:
                for tool_call in tool_calls:
                    func = tool_call.get("function", {})
                    normalized.append({
                        "type": "function_call",
                        "call_id": tool_call.get("id"),
                        "name": func.get("name"),
                        "arguments": func.get("arguments", "{}"),
                    })
                # Add content if present
                if msg.get("content"):
                    normalized.append({"role": role, "content": msg.get("content", "")})
                continue
            
            # Clean regular messages
            cleaned = dict(msg)
            cleaned.pop("tool_calls", None)
            cleaned.pop("tool_call_id", None)
            cleaned.pop("name", None)
            normalized.append(cleaned)
        
        return normalized
    
    async def call_json(self, system: str, user: str) -> Dict[str, Any]:
        """
        Call the API expecting a JSON response.
        
        Args:
            system: System prompt
            user: User message
            
        Returns:
            Parsed JSON dict or empty dict on error
        """
        payload = {
            "model": self.model,
            "input": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "text": {"format": {"type": "json_object"}},
        }
        response = await self._post(payload)
        text = self._extract_text(response)
        try:
            return json.loads(text)
        except Exception:
            return {}

    
    async def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Simple chat call, returns content and tool_calls dict.
        
        Args:
            messages: Chat messages
            tools: Optional tool definitions
            
        Returns:
            Dict with "content" and "tool_calls" keys
        """
        payload = {
            "model": self.model,
            "input": self._normalize_messages_for_responses(messages),
        }
        if tools:
            payload["tools"] = tools
        
        response = await self._post(payload)
        text = self._extract_text(response)
        tool_calls = self._extract_tool_calls(response)
        
        return {
            "content": text,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in tool_calls
            ],
        }
    
    async def call_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        tool_choice: str = "auto",
    ) -> LLMToolCallResult:
        """
        Call the API with tools, returning structured result.
        
        Args:
            messages: Chat messages
            tools: Tool definitions
            tool_choice: "auto", "required", or "none"
            
        Returns:
            LLMToolCallResult with content, tool_calls, and usage
        """
        payload = {
            "model": self.model,
            "input": self._normalize_messages_for_responses(messages),
            "tools": tools,
        }
        
        # Handle tool_choice
        if tool_choice == "required":
            payload["tool_choice"] = "required"
        elif tool_choice == "none":
            payload["tool_choice"] = "none"
        # "auto" is the default, no need to set
        
        # Add temperature if specified
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        
        response = await self._post(payload)
        text = self._extract_text(response)
        tool_calls = self._extract_tool_calls(response)
        usage = self._extract_usage(response)
        
        return LLMToolCallResult(content=text, tool_calls=tool_calls, usage=usage)
    
    async def call_text(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Call the API without tools, returning just text.
        
        Args:
            messages: Chat messages
            max_tokens: Optional max output tokens
            
        Returns:
            Text response
        """
        payload = {
            "model": self.model,
            "input": self._normalize_messages_for_responses(messages),
        }
        if max_tokens:
            payload["max_output_tokens"] = max_tokens
        
        response = await self._post(payload)
        return self._extract_text(response)
