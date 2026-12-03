"""RHOKP MCP client for OpenShift documentation search."""

import asyncio
import json
import logging
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, TypedDict

from langchain_core.tools import BaseTool
from langchain_core.tools.structured import StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from ols import constants
from ols.app.models.config import OpenShiftDocsMCPSettings
from ols.app.models.models import RagChunk

logger = logging.getLogger(__name__)


class ProductFilter(TypedDict):
    """RHOKP search product filter input."""

    product: str
    versions: list[str]


@dataclass(frozen=True)
class RHOKPDocument:
    """One documentation passage returned by RHOKP search."""

    text: str
    doc_url: str
    doc_title: str
    score: float | None = None


class RHOKPSearchError(Exception):
    """RHOKP search could not run."""

    def __init__(self, detail: str) -> None:
        """Store the tool error detail used in the model-visible error payload."""
        super().__init__(detail)
        self.detail = detail


_VERSION_PATTERN = re.compile(r"\s*(\d+)\.(\d+)(?:\.\d+)?\s*")
_OPENSHIFT_PRODUCT = "openshift_container_platform"
_ROSA_PRODUCT_ENV = "OLS_ROSA_PRODUCT"
_CLUSTER_VERSION_ENV = "OCP_CLUSTER_VERSION"
_RHOKP_TOOL_NAME = "search"
_RHOKP_READINESS_RETRIES = 36
_RHOKP_READINESS_BACKOFF_S = 5
_RHOKP_HTTP_TIMEOUT_S = 60.0
_RHOKP_SEARCH_TOOLS: dict[str, BaseTool] = {}


async def _get_rhokp_search_tool(client: MultiServerMCPClient) -> BaseTool:
    """Retry tool discovery until RHOKP MCP exposes its search tool."""
    last_error: Exception | None = None
    for attempt in range(1, _RHOKP_READINESS_RETRIES + 1):
        try:
            tools = await client.get_tools(server_name="rhokp")
            search_tool = next(
                (tool for tool in tools if tool.name == _RHOKP_TOOL_NAME), None
            )
            if search_tool is None:
                raise RuntimeError("RHOKP MCP search tool is unavailable")
            return search_tool
        except Exception as error:
            last_error = error
            logger.warning(
                "RHOKP MCP not ready (attempt %d/%d): %s",
                attempt,
                _RHOKP_READINESS_RETRIES,
                error,
            )
            if attempt < _RHOKP_READINESS_RETRIES:
                await asyncio.sleep(_RHOKP_READINESS_BACKOFF_S)

    raise RuntimeError(
        f"RHOKP MCP search tool unavailable after {_RHOKP_READINESS_RETRIES} attempts"
    ) from last_error


async def initialize_rhokp_mcp(settings: OpenShiftDocsMCPSettings) -> None:
    """Wait for RHOKP MCP during service startup and cache its search tool."""
    url = str(settings.url)
    if url in _RHOKP_SEARCH_TOOLS:
        return

    client = MultiServerMCPClient(
        {
            "rhokp": {
                "transport": "streamable_http",
                "url": url,
                "timeout": _RHOKP_HTTP_TIMEOUT_S,
            }
        }
    )
    _RHOKP_SEARCH_TOOLS[url] = await _get_rhokp_search_tool(client)
    logger.info("RHOKP MCP search tool is ready")


def _product_filters() -> list[ProductFilter] | None:
    """Build RHOKP product/version filters from the cluster environment."""
    version = os.environ.get(_CLUSTER_VERSION_ENV, "")
    match = _VERSION_PATTERN.fullmatch(version)
    if match is None:
        return None

    major_minor = f"{match.group(1)}.{match.group(2)}"
    products: list[ProductFilter] = [
        {"product": _OPENSHIFT_PRODUCT, "versions": [major_minor]}
    ]
    rosa_product = os.environ.get(_ROSA_PRODUCT_ENV, "").strip()
    if rosa_product:
        products.append({"product": rosa_product, "versions": [major_minor]})
    return products


def _normalize_result_for_model(value: Any) -> Any:
    """Add the documented ``docs_url`` alias to RHOKP citation URLs."""
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return value
        normalized = _normalize_result_for_model(decoded)
        if normalized != decoded:
            return json.dumps(normalized, ensure_ascii=False, default=str)
        return value
    if isinstance(value, dict):
        normalized = {
            key: _normalize_result_for_model(nested) for key, nested in value.items()
        }
        online_source_url = normalized.get("online_source_url")
        if "docs_url" not in normalized and isinstance(online_source_url, str):
            normalized["docs_url"] = online_source_url
        return normalized
    if isinstance(value, (list, tuple)):
        return [_normalize_result_for_model(item) for item in value]
    return value


def _serialize_result(result: Any) -> str:
    """Serialize normalized MCP search output for the model and result processor."""
    normalized = _normalize_result_for_model(result)
    if isinstance(normalized, str):
        return normalized
    return json.dumps(normalized, ensure_ascii=False, default=str)


def _iter_json_values(value: Any) -> Iterator[dict[str, Any]]:
    """Yield nested JSON values, decoding JSON strings where possible."""
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return
        yield from _iter_json_values(decoded)
    elif isinstance(value, dict):
        yield value
        for nested in value.values():
            yield from _iter_json_values(nested)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            yield from _iter_json_values(nested)


def _referenced_documents(result: Any) -> list[RagChunk]:
    """Extract citation URLs and titles from RHOKP search results."""
    references: list[RagChunk] = []
    seen_urls: set[str] = set()
    for item in _iter_json_values(result):
        url = item.get("online_source_url") or item.get("docs_url")
        if not isinstance(url, str) or not url or url in seen_urls:
            continue
        title = item.get("title") or item.get("doc_title") or ""
        references.append(RagChunk(text="", doc_url=url, doc_title=str(title)))
        seen_urls.add(url)
    return references


def _document_text(item: dict[str, Any]) -> str:
    """Return the passage text from an RHOKP/Solr document."""
    for key in ("chunk", "text"):
        text = item.get(key)
        if isinstance(text, str) and text.strip():
            return text
    return ""


def _documents_from_result(result: Any) -> list[RHOKPDocument]:
    """Map RHOKP search output to documentation passages.

    RHOKP returns Solr documents under ``response.docs``; test and proxy
    layers may wrap the same documents in ``results`` or return them as a JSON
    string. Walk every decoded value and keep dicts that carry passage text and
    a title or URL, which excludes MCP text content blocks.
    """
    documents: list[RHOKPDocument] = []
    seen: set[tuple[str, str]] = set()
    for item in _iter_json_values(result):
        text = _document_text(item)
        if not text:
            continue
        raw_title = item.get("title") or item.get("doc_title")
        raw_url = item.get("online_source_url") or item.get("docs_url")
        doc_title = raw_title if isinstance(raw_title, str) else ""
        doc_url = raw_url if isinstance(raw_url, str) else ""
        if not (doc_title or doc_url):
            continue
        key = (doc_url, text)
        if key in seen:
            continue
        seen.add(key)
        raw_score = item.get("score")
        score = (
            float(raw_score)
            if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool)
            else None
        )
        documents.append(
            RHOKPDocument(
                text=text,
                doc_url=doc_url,
                doc_title=doc_title or "unknown",
                score=score,
            )
        )
    return documents


async def _invoke_search(settings: OpenShiftDocsMCPSettings, query: str) -> Any:
    """Call the cached RHOKP search tool with code-enforced cluster filters.

    Raises:
        RHOKPSearchError: when filters cannot be built, the tool is not
            initialized, or the MCP search call fails.
    """
    products = _product_filters()
    if products is None:
        raise RHOKPSearchError("cluster_version_unavailable")

    search_tool = _RHOKP_SEARCH_TOOLS.get(str(settings.url))
    if search_tool is None:
        raise RHOKPSearchError("mcp_not_initialized")

    try:
        return await search_tool.ainvoke(
            {
                "query": query,
                "products": products,
                "rows": settings.max_results,
            }
        )
    except Exception as error:
        logger.exception("RHOKP MCP search failed")
        raise RHOKPSearchError("mcp_search_failed") from error


async def search_openshift_docs(
    settings: OpenShiftDocsMCPSettings, query: str
) -> list[RHOKPDocument]:
    """Search RHOKP for passages to inject before the first LLM call.

    Uses the same product/version filters and result limit as the docs tool.
    Returns an empty list when retrieval fails or has no usable passages, so
    the caller can fall back to the docs tool without failing the request.
    """
    try:
        result = await _invoke_search(settings, query)
    except RHOKPSearchError as error:
        logger.warning("RHOKP pre-retrieval skipped: %s", error.detail)
        return []

    documents = _documents_from_result(result)[: settings.max_results]
    logger.info("RHOKP pre-retrieval returned %d document(s)", len(documents))
    return documents


def get_openshift_docs_tool(settings: OpenShiftDocsMCPSettings) -> StructuredTool:
    """Create the local docs tool backed by RHOKP's built-in MCP search tool."""
    tool_refs: list[StructuredTool] = []

    async def _search(
        query: str,
    ) -> list[dict[str, str]] | tuple[list[dict[str, str]], dict[str, Any]]:
        """Call RHOKP search with code-enforced cluster filters."""
        try:
            result = await _invoke_search(settings, query)
        except RHOKPSearchError as error:
            return [
                {
                    "text": json.dumps(
                        {
                            "error": "documentation_search_failed",
                            "detail": error.detail,
                        }
                    )
                }
            ]

        references = _referenced_documents(result)
        output = [{"text": _serialize_result(result)}]
        return output, {"referenced_documents": references}

    tool = StructuredTool.from_function(
        coroutine=_search,
        name=constants.OPENSHIFT_DOCS_TOOL_NAME,
        description=(
            "Search published Red Hat OpenShift documentation through RHOKP. "
            "Returns documentation results and citations; cite source URLs from results."
        ),
        metadata={
            constants.OLS_INTERNAL_TOOL_METADATA_KEY: constants.OPENSHIFT_DOCS_TOOL_NAME,
            "tools_token_budget": 0,
            "annotations": {"readOnlyHint": True},
        },
    )
    tool_refs.append(tool)
    return tool
