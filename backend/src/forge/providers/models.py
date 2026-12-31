from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

from forge.model_names import validate_model_name


class ToolDefinition(BaseModel):
    name: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    description: str = Field(default="", max_length=2048)
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )


class ToolCall(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    name: str = Field(min_length=1, max_length=64)
    arguments: dict[str, Any] = Field(default_factory=dict)
    thought_signature: str | None = Field(default=None, exclude=True)


class ToolResult(BaseModel):
    call_id: str | None = None
    name: str = Field(min_length=1, max_length=64)
    content: str = Field(default="", max_length=64_000)
    ok: bool = True
    # Repository tools populate this from their typed result/arguments.  It is
    # deliberately separate from content: tool output can contain source code,
    # URLs, and prose which must not become repository-path provenance.
    observed_paths: list[str] = Field(default_factory=list, exclude=True)
    command_exit_code: int | None = Field(default=None, exclude=True)
    command_timed_out: bool | None = Field(default=None, exclude=True)
    command_output_truncated: bool = Field(default=False, exclude=True)
    command_status: str | None = Field(default=None, exclude=True)
    # Where the command ran or would have run (M6.3): never sent to the model.
    command_backend: str | None = Field(default=None, exclude=True)
    command_isolation: str | None = Field(default=None, exclude=True)
    command_image_id: str | None = Field(default=None, exclude=True)
    command_run_id: str | None = Field(default=None, exclude=True)
    # What the command changed in the workspace (M6.3). The model sees the
    # listed paths in ``content``; these carry the counts. None: unknown.
    command_changed_path_count: int | None = Field(default=None, exclude=True)
    command_outside_link_count: int | None = Field(default=None, exclude=True)
    write_changed: bool | None = Field(default=None, exclude=True)
    # True only when the user declined a proposed write; nothing was written.
    write_denied: bool = Field(default=False, exclude=True)


class AssistantMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str = Field(default="", max_length=64_000)
    tool_calls: list[ToolCall] = Field(default_factory=list)


class ProviderResponse(BaseModel):
    model: str = Field(min_length=1, max_length=255)
    content: str = Field(default="", max_length=64_000)
    message: AssistantMessage | None = Field(default=None, exclude=True)
    tool_calls: list[ToolCall] = Field(default_factory=list, exclude=True)
    done: bool = True
    # How a request's ``response_schema`` was applied, when a provider reports
    # it: "enforced" (decoding was constrained by the schema) or
    # "fallback_unconstrained" (the provider rejected the schema and the
    # request was repeated without it). None: no schema, or not reported.
    # Internal metadata: excluded from serialized API responses.
    structured_output: Literal["enforced", "fallback_unconstrained"] | None = Field(default=None, exclude=True)
    # Why generation ended, when a provider reports it: "stop" (the model
    # finished) or "length" (the output-token limit cut it off). None: other
    # or not reported. Internal metadata, like ``structured_output``.
    finish_reason: Literal["stop", "length"] | None = Field(default=None, exclude=True)
    # Output tokens the provider reports as spent on reasoning ("thinking")
    # rather than the answer; they count against ``max_tokens``. None: not reported.
    reasoning_tokens: int | None = Field(default=None, ge=0, exclude=True)

    def model_post_init(self, __context: Any) -> None:
        if self.message is None:
            object.__setattr__(
                self,
                "message",
                AssistantMessage(
                    role="assistant",
                    content=self.content,
                    tool_calls=list(self.tool_calls),
                ),
            )
        else:
            if not self.content and self.message.content:
                object.__setattr__(self, "content", self.message.content)
            if not self.tool_calls and self.message.tool_calls:
                object.__setattr__(self, "tool_calls", list(self.message.tool_calls))


class GenerationResult(ProviderResponse):
    pass


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = Field(default="", max_length=64_000)
    name: str | None = Field(default=None, max_length=64)
    tool_call_id: str | None = Field(default=None, max_length=128)
    tool_calls: list[ToolCall] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_content_or_tool_calls(self) -> "ChatMessage":
        if not self.content and not self.tool_calls:
            raise ValueError("Message must have non-empty content or at least one tool call")
        return self


class GenerationRequest(BaseModel):
    model: str = Field(min_length=1, max_length=255)
    messages: list[ChatMessage] = Field(min_length=1, max_length=64)
    max_tokens: int = Field(default=1024, gt=0, le=8192)
    tools: list[ToolDefinition] = Field(default_factory=list)
    tool_choice: Literal["auto", "required"] | None = None
    # Optional sampling temperature; providers that do not support it ignore it.
    temperature: float | None = Field(default=None, ge=0, le=2)
    # Providers that support constrained output may use this JSON Schema for
    # the assistant content. It is optional so the provider-neutral request
    # remains usable by adapters without structured-output support.
    response_schema: dict[str, Any] | None = None

    @field_validator("model")
    @classmethod
    def model_must_be_safe(cls, value: str) -> str:
        # Clients choose the model per request and Gemini puts it in the URL path.
        return validate_model_name(value)


class GenerationChunk(BaseModel):
    content: str
    done: bool
    model: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
