"""
Convert RTF / XML / HTML blobs to plain text for de-identification.

    XML  -> one "Name: value" line per tag text and per attribute
            <Patient FirstName="Jane"><DOB>01/02/1970</DOB></Patient>  ->  FirstName: Jane
                                                                           DOB: 01/02/1970
    HTML -> visible text, one line per block
    RTF  -> striprtf (same as run_rtf_to_text)

Needs: pip install beautifulsoup4 lxml striprtf

Spark:
    from cerner_utils.text_utils import run_blob_to_text
    df = run_blob_to_text(df, ["BLOB_CONTENTS"])

pandas:
    from cerner_utils.text_utils import run_blob_to_text_pandas
    table_df = run_blob_to_text_pandas(table_df, ["BLOB_CONTENTS"])
"""

import warnings

import pandas as pd
from bs4 import BeautifulSoup
from striprtf.striprtf import rtf_to_text

try:
    import lxml  # noqa: F401  -- needed for the XML parser ("lxml-xml")
except ImportError as e:
    raise ImportError("text_utils needs lxml for XML: pip install lxml") from e

try:  # bs4 >= 4.11: silence the notice when an HTML fallback meets XML-like text
    from bs4 import XMLParsedAsHTMLWarning
    warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
except ImportError:
    pass

SKIP_ATTRS = {"type"}          # Cerner type hints like type="string" carry no content
HTML_TAGS = {"!doctype", "html", "head", "body", "div", "p", "span", "table", "br", "font", "b", "i", "u", "ul", "ol", "li", "h1", "h2", "h3"}


def _first_tag(s):
    """Name of the first tag: "<p class=x>" -> "p", "<Patient>" -> "patient", "<br/>" -> "br"."""
    return s[1:].split(">")[0].split()[0].rstrip("/").lower() if s.startswith("<") and len(s) > 1 else ""


def xml_to_text(raw):
    soup = BeautifulSoup(raw, "lxml-xml")             # tolerant XML parser, keeps tag-name case
    lines = []
    for tag in soup.find_all(True):
        for name, value in tag.attrs.items():
            if name not in SKIP_ATTRS and str(value).strip():
                lines.append(f"{name}: {str(value).strip()}")
        text = " ".join(s.strip() for s in tag.find_all(string=True, recursive=False) if s.strip())
        if text:
            lines.append(f"{tag.name}: {text}")
    return "\n".join(lines)


def html_to_text(raw):
    return BeautifulSoup(raw, "html.parser").get_text(separator="\n", strip=True)


def blob_to_text(raw):
    """Detect the format and convert. Never raises: returns "" for empty or unreadable input."""
    if not isinstance(raw, str) or not raw.strip():
        return ""
    s = raw.strip()
    try:
        if s.startswith("{\\rtf"):
            return rtf_to_text(s.replace("\\\\", "\\"), errors="ignore")
        if _first_tag(s) in HTML_TAGS:
            return html_to_text(s)
        if s.startswith("<"):
            return xml_to_text(s)
        return s                                          # already plain text
    except Exception:
        return html_to_text(s)                            # last resort: strip whatever tags there are


def run_blob_to_text_pandas(table_df, cols_list):
    """pandas: return a copy with each column converted to plain text."""
    df = table_df.copy()
    for col in cols_list:
        df[col] = df[col].apply(blob_to_text)
    return df


def run_blob_to_text(df, cols_list):
    """Spark: replace each column with plain text (RTF, XML, HTML or plain, detected per row)."""
    from pyspark.sql import functions as F                 # imported here, so pandas use needs no Spark
    from pyspark.sql.functions import pandas_udf
    from pyspark.sql.types import StringType

    @pandas_udf(StringType())
    def blob_udf(s: pd.Series) -> pd.Series:             # type hints tell Spark it's a Series -> Series UDF
        return s.apply(blob_to_text)

    return df.withColumns({c: blob_udf(F.col(c)) for c in cols_list})
