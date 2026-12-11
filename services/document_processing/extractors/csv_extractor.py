"""CSV extractor — turns tabular data into row-descriptive prose.

Instead of dumping the raw CSV text (which the LLM reads poorly), we
expand each row into `Column: value, Column: value ...` which embeds
and retrieves far better.
"""
from __future__ import annotations

import csv as csv_module
import io
from pathlib import Path

from services.document_processing.exceptions import ExtractionError
from services.document_processing.extractors.base import Extractor, ExtractionResult
from utils.logger import get_logger

logger = get_logger(__name__)

MAX_ROWS = 5000  # Safety cap for very large CSVs


class CsvExtractor(Extractor):
    method_name = "csv_reader"

    def extract(self, path: Path) -> ExtractionResult:
        try:
            raw = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            logger.warning("CSV not UTF-8 | path=%s — falling back to latin-1",
                           path.name)
            try:
                raw = path.read_text(encoding="latin-1")
            except Exception as exc:
                raise ExtractionError(f"CSV could not be read: {exc}") from exc
        except Exception as exc:
            raise ExtractionError(f"CSV could not be read: {exc}") from exc

        try:
            # Sniff the dialect so tab-separated files also work.
            sample = raw[:4096]
            try:
                dialect = csv_module.Sniffer().sniff(sample)
            except csv_module.Error:
                dialect = csv_module.excel
            reader = csv_module.reader(io.StringIO(raw), dialect=dialect)
            rows = list(reader)
        except csv_module.Error as exc:
            raise ExtractionError(f"CSV parse failed: {exc}") from exc

        if not rows:
            raise ExtractionError("CSV is empty.")

        truncated = False
        if len(rows) > MAX_ROWS + 1:  # +1 for header
            rows = rows[: MAX_ROWS + 1]
            truncated = True
            logger.warning(
                "CSV truncated | path=%s original=? kept=%s", path.name, MAX_ROWS,
            )

        header = [h.strip() for h in rows[0]] if rows else []
        parts: list[str] = []
        if header:
            parts.append(f"CSV columns: {', '.join(header)}")
            parts.append("")

        data_rows = rows[1:] if header else rows
        for i, row in enumerate(data_rows, start=2 if header else 1):
            if not any(str(cell).strip() for cell in row):
                continue
            if header and len(row) == len(header):
                row_desc = ", ".join(
                    f"{h}: {v}" for h, v in zip(header, row) if str(v).strip()
                )
            else:
                row_desc = " | ".join(str(v) for v in row if str(v).strip())
            if row_desc:
                parts.append(f"Row {i}: {row_desc}")

        if truncated:
            parts.append(f"\n(Note: CSV truncated to first {MAX_ROWS} rows.)")

        full_text = "\n".join(parts)
        if not full_text.strip():
            raise ExtractionError("CSV contains no extractable data.")

        logger.info(
            "CSV extracted | path=%s rows=%s chars=%s",
            path.name, len(rows), len(full_text),
        )
        return ExtractionResult(method=self.method_name, full_text=full_text)
