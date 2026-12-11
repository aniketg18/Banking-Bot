"""XLSX extractor — reads Excel sheet by sheet, row by row, into prose."""
from __future__ import annotations

from pathlib import Path

from services.document_processing.exceptions import ExtractionError
from services.document_processing.extractors.base import Extractor, ExtractionResult
from utils.logger import get_logger

logger = get_logger(__name__)

MAX_ROWS_PER_SHEET = 2000  # Per-sheet safety cap


class XlsxExtractor(Extractor):
    method_name = "openpyxl"

    def extract(self, path: Path) -> ExtractionResult:
        try:
            from openpyxl import load_workbook
            from openpyxl.utils.exceptions import InvalidFileException
        except ImportError as exc:  # pragma: no cover
            raise ExtractionError(
                "XLSX support requires the 'openpyxl' package. "
                "Run: pip install openpyxl"
            ) from exc

        try:
            wb = load_workbook(path, data_only=True, read_only=True)
        except InvalidFileException as exc:
            raise ExtractionError(
                "XLSX could not be opened — the file may be corrupt or a "
                "legacy .xls format. Save as .xlsx and retry."
            ) from exc
        except Exception as exc:
            raise ExtractionError(f"XLSX could not be opened: {exc}") from exc

        sections: list[str] = []
        total_rows = 0

        try:
            for sheet_name in wb.sheetnames:
                sheet = wb[sheet_name]
                sections.append(f"=== Sheet: {sheet_name} ===")

                rows = list(sheet.iter_rows(values_only=True))
                if not rows:
                    sections.append("(empty)")
                    sections.append("")
                    continue

                truncated = False
                if len(rows) > MAX_ROWS_PER_SHEET + 1:
                    rows = rows[: MAX_ROWS_PER_SHEET + 1]
                    truncated = True

                total_rows += len(rows)

                header_row = rows[0] if rows else ()
                header: list[str] = [
                    str(h).strip() if h is not None else "" for h in header_row
                ]
                has_header = any(h for h in header)

                if has_header:
                    sections.append(
                        "Columns: " + ", ".join(h for h in header if h)
                    )
                    data_start = 1
                else:
                    data_start = 0

                for i, row in enumerate(rows[data_start:], start=data_start + 1):
                    if all(c is None or str(c).strip() == "" for c in row):
                        continue
                    if has_header:
                        pairs = [
                            f"{header[j]}: {v}"
                            for j, v in enumerate(row)
                            if j < len(header) and header[j] and v is not None
                            and str(v).strip() != ""
                        ]
                        row_desc = ", ".join(pairs)
                    else:
                        row_desc = " | ".join(
                            str(v) for v in row
                            if v is not None and str(v).strip() != ""
                        )
                    if row_desc:
                        sections.append(f"Row {i}: {row_desc}")

                if truncated:
                    sections.append(
                        f"(Sheet truncated to first {MAX_ROWS_PER_SHEET} rows.)"
                    )
                sections.append("")
        finally:
            wb.close()

        full_text = "\n".join(sections).strip()
        if not full_text:
            raise ExtractionError("XLSX contains no extractable content.")

        logger.info(
            "XLSX extracted | path=%s sheets=%s rows=%s chars=%s",
            path.name, len(wb.sheetnames), total_rows, len(full_text),
        )
        return ExtractionResult(method=self.method_name, full_text=full_text)
