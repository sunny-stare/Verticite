"""Document parsers producing normalized text with section and page spans."""

from groundrag.ingestion.parsers.html import parse_html
from groundrag.ingestion.parsers.markdown import parse_markdown
from groundrag.ingestion.parsers.pdf import parse_pdf

__all__ = ["parse_html", "parse_markdown", "parse_pdf"]
