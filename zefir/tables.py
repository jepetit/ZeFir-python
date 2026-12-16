"""Reading tabular data files (CSV/TXT, Excel, Igor .itx) into {name: values}.

The real format is detected from the file content, not from its extension
(a file shown as "CSV" by Windows may actually be an Excel workbook).
Excel .xlsx files are read with openpyxl when it is installed, otherwise with
a small built-in reader (standard library only).
"""
from __future__ import annotations

import io
import re
import warnings
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from .io import read_itx

_XLSX_MAGIC = b"PK\x03\x04"
_XLS_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


def detect_format(path: str) -> str:
    """Return "xlsx", "xls", "itx" or "text" from the first bytes of the file."""
    with open(path, "rb") as f:
        head = f.read(512)
    if head.startswith(_XLSX_MAGIC):
        return "xlsx"
    if head.startswith(_XLS_MAGIC):
        return "xls"
    if head.lstrip().upper().startswith(b"IGOR"):
        return "itx"
    return "text"


def read_table(path: str) -> dict:
    """Read a data file into {column_name: numpy array or DatetimeIndex}.

    Numeric columns (with "." or "," as decimal separator) become float arrays,
    date columns become DatetimeIndex (day first for ambiguous dates such as
    01/02/2014); other text columns are ignored.
    """
    fmt = detect_format(path)
    if fmt == "itx":
        return read_itx(path)
    if fmt == "xlsx":
        df = _read_xlsx(path)
    elif fmt == "xls":
        try:
            df = pd.read_excel(path)
        except ImportError:
            raise ValueError("This file is an old Excel workbook (.xls). Open it in Excel and save it "
                             "as .xlsx or as CSV, then load it again.") from None
    else:
        df = _read_text(path)
    return columns_to_arrays(df)


# ---------------------------------------------------------------------------
# Text files (CSV, TXT, TSV...)
# ---------------------------------------------------------------------------

def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def _guess_sep(text: str) -> str:
    lines = [l for l in text.splitlines() if l.strip()][:20]
    if not lines:
        raise ValueError("The file is empty")
    best, score = None, 0
    for sep in ("\t", ";", ",", "|"):
        counts = [l.count(sep) for l in lines]
        if min(counts) > 0 and len(set(counts)) == 1 and counts[0] > score:
            best, score = sep, counts[0]
    if best is None:
        for sep in ("\t", ";", ","):
            if lines[0].count(sep):
                return sep
        return r"\s+"
    return best


def _read_text(path: str) -> pd.DataFrame:
    with open(path, "rb") as f:
        text = _decode(f.read())
    sep = _guess_sep(text)
    return pd.read_csv(io.StringIO(text), sep=sep, dtype=str, engine="python",
                       skipinitialspace=True)


# ---------------------------------------------------------------------------
# Excel .xlsx
# ---------------------------------------------------------------------------

def _read_xlsx(path: str) -> pd.DataFrame:
    try:
        import openpyxl  # noqa: F401
        return pd.read_excel(path, engine="openpyxl")
    except ImportError:
        return read_xlsx_basic(path)


_BUILTIN_DATE_FMTS = set(range(14, 23)) | {45, 46, 47}


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def _is_date_format(code: str) -> bool:
    code = re.sub(r'"[^"]*"|\[[^\]]*\]|\\.', "", code.lower())
    return bool(re.search(r"[dy]", code)) or bool(re.search(r"h.*m|m.*s", code))


def read_xlsx_basic(path: str, sheet: int = 0) -> pd.DataFrame:
    """Minimal .xlsx reader (first sheet by default) using only the standard library.

    Reads cell values, shared strings and date formats; the first row is the header.
    """
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())

        def xml(name):
            return ET.fromstring(z.read(name)) if name in names else None

        wb = xml("xl/workbook.xml")
        date1904 = any(_local(e.tag) == "workbookPr" and e.get("date1904") in ("1", "true")
                       for e in wb.iter())
        sheets = [e for e in wb.iter() if _local(e.tag) == "sheet"]
        rels = xml("xl/_rels/workbook.xml.rels")
        targets = {e.get("Id"): e.get("Target") for e in rels.iter()} if rels is not None else {}
        rid = next((v for k, v in sheets[sheet].attrib.items() if k.endswith("}id")), None)
        target = targets.get(rid, f"worksheets/sheet{sheet + 1}.xml").lstrip("/")
        sheet_path = target if target.startswith("xl/") else "xl/" + target

        shared = []
        sst = xml("xl/sharedStrings.xml")
        if sst is not None:
            for si in sst:
                shared.append("".join(t.text or "" for t in si.iter() if _local(t.tag) == "t"))

        date_styles = []
        st = xml("xl/styles.xml")
        if st is not None:
            custom = {int(e.get("numFmtId")): e.get("formatCode", "")
                      for e in st.iter() if _local(e.tag) == "numFmt"}
            xfs = next((e for e in st if _local(e.tag) == "cellXfs"), None)
            for xf in (xfs if xfs is not None else []):
                fid = int(xf.get("numFmtId", 0))
                date_styles.append(fid in _BUILTIN_DATE_FMTS or (fid in custom and _is_date_format(custom[fid])))

        rows = []
        for row in ET.fromstring(z.read(sheet_path)).iter():
            if _local(row.tag) != "row":
                continue
            cells = {}
            for c in row:
                if _local(c.tag) != "c":
                    continue
                ref = c.get("r", "")
                letters = re.match(r"[A-Z]+", ref)
                if letters:
                    col = 0
                    for ch in letters.group():
                        col = col * 26 + ord(ch) - 64
                    col -= 1
                else:
                    col = len(cells)
                t = c.get("t")
                v = next((e.text for e in c if _local(e.tag) == "v"), None)
                if t == "inlineStr":
                    val = "".join(e.text or "" for e in c.iter() if _local(e.tag) == "t")
                elif v is None:
                    val = None
                elif t == "s":
                    val = shared[int(v)]
                elif t in ("str", "e"):
                    val = v
                elif t == "b":
                    val = float(v)
                else:
                    val = float(v)
                    s = c.get("s")
                    if s is not None and int(s) < len(date_styles) and date_styles[int(s)]:
                        origin = pd.Timestamp("1904-01-01") if date1904 else pd.Timestamp("1899-12-30")
                        val = (origin + pd.to_timedelta(val, unit="D")).round("s")
                cells[col] = val
            rows.append(cells)
    if not rows:
        raise ValueError("The Excel sheet is empty")
    ncol = max(max(r) for r in rows if r) + 1
    header = [str(rows[0].get(i, f"col{i + 1}")) for i in range(ncol)]
    data = [[r.get(i) for i in range(ncol)] for r in rows[1:]]
    return pd.DataFrame(data, columns=header)


# ---------------------------------------------------------------------------
# Column conversion
# ---------------------------------------------------------------------------

def _to_dates(s: pd.Series) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        iso = pd.to_datetime(s, errors="coerce", format="ISO8601")
        if iso.notna().mean() > 0.9:
            return iso
        return pd.to_datetime(s, errors="coerce", dayfirst=True)


def columns_to_arrays(df: pd.DataFrame) -> dict:
    """Convert DataFrame columns to float arrays or DatetimeIndex (text columns are dropped)."""
    out = {}
    for col in df.columns:
        s = df[col]
        name = str(col).strip()
        if pd.api.types.is_datetime64_any_dtype(s.dtype):
            out[name] = pd.DatetimeIndex(s)
            continue
        if pd.api.types.is_numeric_dtype(s.dtype) or pd.api.types.is_bool_dtype(s.dtype):
            out[name] = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
            continue
        if s.map(lambda v: isinstance(v, (pd.Timestamp, np.datetime64))).mean() > 0.9:
            out[name] = pd.DatetimeIndex(pd.to_datetime(s, errors="coerce"))
            continue
        txt = s.astype(object).where(s.notna(), None).map(lambda v: None if v is None else str(v).strip())
        txt = pd.Series(txt, dtype=object).replace({"": None, "nan": None, "NaN": None, "None": None})
        valid = txt.notna()
        if not valid.any():
            continue
        num = pd.to_numeric(txt.str.replace(" ", "", regex=False).str.replace(" ", "", regex=False)
                            .str.replace(",", ".", regex=False), errors="coerce")
        if num[valid].notna().mean() > 0.9:
            out[name] = num.to_numpy(dtype=float)
            continue
        dt = _to_dates(txt)
        if dt[valid].notna().mean() > 0.9:
            out[name] = pd.DatetimeIndex(dt)
    if not out:
        raise ValueError("No numeric or date column found in the file")
    return out
