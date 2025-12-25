"""Data models for module extraction system using Pydantic."""
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class NormalizedPage(BaseModel):
    """Represents a normalized documentation page."""
    url: str
    title: str
    content: str
    content_hash: str
    headings: List[str] = Field(default_factory=list)


class ModuleCandidate(BaseModel):
    """Represents a candidate module extracted from documentation."""
    name: str
    source_pages: List[str]
    extracted_content: List[str]
    headings: List[str] = Field(default_factory=list)


class Submodule(BaseModel):
    """Represents a submodule within a module."""
    name: str
    description: str


class Module(BaseModel):
    """Final module structure matching output schema."""
    module: str
    Description: str
    Submodules: Dict[str, str] = Field(default_factory=dict)


class ExtractionResult(BaseModel):
    """Complete extraction result."""
    modules: List[Module]
    grounding_score: float = 1.0
    schema_valid: bool = True
    duplicate_rate: float = 0.0
