from typing import Literal

from pydantic import BaseModel, Field, field_validator

Language = Literal["auto", "en", "te"]


class _Text(BaseModel):
    @field_validator("text", mode="before", check_fields=False)
    @classmethod
    def _strip(cls, value):  # "          " passed min_length=10 and ran the whole pipeline on nothing
        return value.strip() if isinstance(value, str) else value


class TextRequest(_Text):
    text: str = Field(..., min_length=10, max_length=20000)
    language: Language = "auto"
    explain: bool = True
    verify_claims: bool = False


class ExplainRequest(_Text):
    text: str = Field(..., min_length=10, max_length=20000)
    language: Language = "auto"
    record_id: int | None = None  # history entry to add the highlights to


class ClaimsRequest(_Text):
    text: str = Field(..., min_length=10, max_length=20000)
    language: Language = "auto"
