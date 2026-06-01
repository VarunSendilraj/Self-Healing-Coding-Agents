import os
import re
import time
from typing import List, Dict, Union, Literal, get_args, Any
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
# Assuming langchain_openai and langchain_deepseek are installed
# or langchain_community for ChatDeepseek


load_dotenv()


try:
    from langchain_openai import ChatOpenAI
except ImportError:
    ChatOpenAI = None 
try:
    from langchain_deepseek import ChatDeepSeek
except ImportError:
    ChatDeepSeek = None


SUPPORTED_PROVIDERS_LITERAL = Literal["openai", "deepseek"]
# Backwards-compatible alias expected by tests and external imports
SUPPORTED_PROVIDERS = SUPPORTED_PROVIDERS_LITERAL
SUPPORTED_PROVIDER_NAMES: List[str] = list(get_args(SUPPORTED_PROVIDERS_LITERAL))

# Internal mapping; do not expose concrete names in user-facing errors (see Issue 3)
ENV_VAR_MAP: Dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
}

class LLMServiceError(Exception):
    """Custom exception for LLMService errors."""
    pass

class LLMService:
    """
    Abstraction layer for interacting with LLM providers.
    Currently supports OpenAI and Deepseek (via an OpenAI-compatible API or specific SDK).
    """
    def __init__(
        self,
        provider: SUPPORTED_PROVIDERS_LITERAL,
        model_name: str,
        api_key: str = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        # base_url: str = None, # Useful for self-hosted or non-standard OpenAI-compatible APIs
        _testing_mock: bool = False,  # Private flag for test-only mock subclasses (e.g. MockLLMService).
                                      # When True, skips provider validation, key resolution, and client init.
                                      # _client remains None; invoke() will raise if not overridden.
                                      # ONLY for tests; do NOT use in production code. Replaces the prior
                                      # fragile name-based `startswith("mock")` hack (see review Issues 2,4,12).
    ):
        self.provider = provider
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        # self.base_url = base_url # Not used for now, but can be added

        # Explicit test-only bypass (preferred over name-based hack for security/correctness).
        # This must run BEFORE provider validation and key resolution.
        if _testing_mock:
            self.api_key = api_key or "mock"
            self._client = None
            return

        # Check for provider support FIRST
        if self.provider not in get_args(SUPPORTED_PROVIDERS_LITERAL):
            raise LLMServiceError(f"Unsupported LLM provider: {self.provider}")

        if api_key:
            self.api_key = api_key
        else:
            env_var = ENV_VAR_MAP.get(self.provider)
            self.api_key = os.getenv(env_var) if env_var else None

        if not self.api_key:
            raise LLMServiceError(
                f"API key for {self.provider} not found. "
                "Please provide it directly or set the appropriate API key "
                f"environment variable for the {self.provider} provider."
            )

        self._client = self._initialize_client()

    def _initialize_client(self):
        """Initializes the LLM client based on the provider."""
        if self.provider == "openai":
            if ChatOpenAI is None:
                raise LLMServiceError("langchain_openai is not installed. Please install it to use the OpenAI provider.")
            return ChatOpenAI(
                model_name=self.model_name,
                api_key=self.api_key,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                # openai_api_base=self.base_url if self.base_url else None, # if using base_url
            )
        elif self.provider == "deepseek":
            if ChatDeepSeek is None:
                raise LLMServiceError("ChatDeepSeek not found. Ensure langchain-deepseek is installed.")
            # Pass api_key explicitly (resolved in __init__) for consistency with OpenAI path
            # and to support direct api_key= param (langchain-deepseek accepts api_key).
            return ChatDeepSeek(
                model=self.model_name,
                api_key=self.api_key,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        else:
            raise LLMServiceError(f"Unsupported LLM provider: {self.provider}")

    def _prepare_messages(self, messages: List[Dict[str, str]]) -> List[BaseMessage]:
        """Converts a list of message dicts to LangChain message objects."""
        lc_messages = []
        for msg in messages:
            role = msg.get("role", "").lower()
            content = msg.get("content", "")
            if role == "system":
                lc_messages.append(SystemMessage(content=content))
            elif role == "user":
                lc_messages.append(HumanMessage(content=content))
            elif role == "assistant":
                lc_messages.append(AIMessage(content=content))
            else:
                raise LLMServiceError(f"Unsupported message role: {role}")
        return lc_messages

    def _call_client_with_retry(self, lc_messages: List[BaseMessage], max_retries: int = 3) -> Any:
        """Internal: invoke client with basic exponential backoff retry for transient failures.

        Retries on likely-transient errors (rate limits, timeouts, server 5xx, connection issues).
        Max 3 attempts by default (0 + 2 retries). No retries for auth or permanent errors.
        Addresses review Issue 7 (no retries).
        """
        last_err: Union[Exception, None] = None
        for attempt in range(max_retries):
            try:
                return self._client.invoke(lc_messages)
            except Exception as e:
                last_err = e
                err_str = str(e).lower()
                # Heuristic for transient; be conservative to avoid hiding real bugs
                is_transient = any(
                    kw in err_str
                    for kw in ("rate", "limit", "429", "timeout", "503", "502", "504", "connection", "temporar", "server error", "overloaded")
                )
                if attempt == max_retries - 1 or not is_transient:
                    break
                delay = (2 ** attempt) * 0.5  # 0.5s, 1s, 2s base
                time.sleep(delay)
        # Re-raise the last error (will be wrapped by caller)
        if last_err:
            raise last_err
        raise LLMServiceError("Unexpected retry state")

    def _parse_json_content(self, content: Union[str, Dict, Any]) -> Dict:
        """Robust helper for expect_json parsing.

        Handles common LLM output variations:
        - direct JSON
        - ```json ... ``` fences (with/without ws, newlines, lang specifier)
        - ``` ... ``` generic
        - explanatory text before/after the JSON block
        - simple outer object/array extraction fallback

        Uses stdlib re + json (no new deps). Does not auto-retry (same content on re-call);
        callers or future with_structured_output should handle.
        See TODO in invoke.
        """
        import json  # local to avoid top-level if unused elsewhere

        if isinstance(content, dict):
            return content
        if not isinstance(content, str):
            raise LLMServiceError(f"Unexpected response content type for JSON: {type(content)}")

        text = content.strip()

        # 1. Try direct parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # 2. Extract from markdown code fences (flexible: ```json\n{..}\n``` or ``` {..} ``` )
        # Handles leading text, trailing text, newlines, optional 'json' after ```
        fence_match = re.search(r"```(?:\s*json\s*)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
        if fence_match:
            json_str = fence_match.group(1).strip()
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                pass

        # 3. Heuristic: find outermost JSON object or array in the response (for un-fenced or mixed output)
        for start_char, end_char in (("{", "}"), ("[", "]")):
            start_idx = text.find(start_char)
            end_idx = text.rfind(end_char)
            if start_idx != -1 and end_idx > start_idx:
                candidate = text[start_idx : end_idx + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    pass

        # All attempts failed
        raise LLMServiceError(
            f"Failed to parse LLM output as JSON. Raw output: {text[:500]}..."
        )

    def invoke(
        self,
        messages: List[Dict[str, str]],
        expect_json: bool = False
    ) -> Union[str, Dict]:
        """
        Sends messages to the LLM and gets a response.

        Args:
            messages: A list of message dictionaries, e.g.,
                      [{"role": "system", "content": "You are helpful."},
                       {"role": "user", "content": "Hello!"}]
            expect_json: If True, attempts to parse the LLM output as JSON using
                         robust _parse_json_content (fence-aware + fallback extraction).
                         For production JSON reliability, prefer updating callers to use
                         LangChain .with_structured_output(Pydantic) on the client.

        Returns:
            The LLM's response as a string, or a dictionary if expect_json is True.
        
        Raises:
            LLMServiceError: If there's an issue with the API call or response parsing.
        """
        if not self._client:
            raise LLMServiceError("LLM client not initialized.")

        lc_messages = self._prepare_messages(messages)

        try:
            # Use retry wrapper for client calls (addresses Issue 7 resilience)
            if expect_json:
                # TODO: Use the .with_structured_output() method (or output_parsers) if/when
                # callers can supply a Pydantic model or JSON schema. This central helper
                # + retry is the minimal hardening without API changes to invoke().
                # LangChain supports it for OpenAI/DeepSeek-compatible models.
                response = self._call_client_with_retry(lc_messages)
                content = getattr(response, "content", response)
                return self._parse_json_content(content)

            else:
                response = self._call_client_with_retry(lc_messages)
                if hasattr(response, "content"):
                    return response.content
                else:  # Fallback for older or different response structures
                    return str(response)

        except LLMServiceError:
            # Preserve our own errors (e.g. parse) without double-wrapping
            raise
        except Exception as e:
            # Catching general exceptions from LLM client calls (after retries exhausted)
            raise LLMServiceError(f"Error invoking LLM provider {self.provider}: {e}")

# Example Usage (for demonstration, typically you'd use this in your agents)
if __name__ == '__main__':
    print("LLMService module loaded.")
    # This example won't run without actual API keys set as environment variables
    # e.g., export OPENAI_API_KEY="your_key" or export DEEPSEEK_API_KEY="your_key"

    # Example for OpenAI (requires OPENAI_API_KEY to be set)
    # try:
    #     print("\nAttempting OpenAI Example:")
    #     openai_service = LLMService(provider="openai", model_name="gpt-3.5-turbo")
    #     openai_messages = [
    #         {"role": "system", "content": "You are a helpful assistant that provides concise answers."},
    #         {"role": "user", "content": "What is the capital of France?"}
    #     ]
    #     response_openai = openai_service.invoke(openai_messages)
    #     print(f"OpenAI Response: {response_openai}")

    #     openai_messages_json = [
    #         {"role": "system", "content": "You are a helpful assistant. Respond in JSON format."},
    #         {"role": "user", "content": "Provide details for a user with name 'John Doe' and age 30."}
    #     ]
    #     # To make this work reliably, the prompt must strongly guide the LLM to output JSON.
    #     # E.g., "Respond with a JSON object containing keys 'name' and 'age'."
    #     response_openai_json = openai_service.invoke(openai_messages_json, expect_json=True)
    #     print(f"OpenAI JSON Response: {response_openai_json}")

    # except LLMServiceError as e:
    #     print(f"OpenAI Example Error: {e}")
    # except Exception as e:
    #     print(f"An unexpected error occurred in OpenAI example: {e}")


    # Example for Deepseek (requires DEEPSEEK_API_KEY to be set)
    #try:
    #     print("\nAttempting Deepseek Example:")
    #    # Ensure you have the correct model name for Deepseek
    #    deepseek_service = LLMService(provider="deepseek", model_name="deepseek-chat") # Or other valid model
    #    deepseek_messages = [
    #        {"role": "system", "content": "You are a poetic assistant, skilled in explaining complex programming concepts with creative flair."},
    #        {"role": "user", "content": "Explain recursion in Python."}
    #    ]
    #    response_deepseek = deepseek_service.invoke(deepseek_messages)
    #    print(f"Deepseek Response: {response_deepseek}")
    #except LLMServiceError as e:
    #    print(f"Deepseek Example Error: {e}")
    #except Exception as e:
    #    print(f"An unexpected error occurred in Deepseek example: {e}")
    
    print("\nTo run examples, uncomment them and ensure API keys (OPENAI_API_KEY, DEEPSEEK_API_KEY) are set in your environment.") 
