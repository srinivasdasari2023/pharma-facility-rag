"""Equipment register: assets, how they depend on each other, and work orders.

Dependency and work-order questions are answered by fixed SQL. A language model never writes a
query, so it cannot invent a dependency or change a record.
"""

import csv
import re
import sqlite3
from pathlib import Path

from pydantic import BaseModel

from facility_rag.models import Answer, Citation
from facility_rag.store import Store

TAG = re.compile(r"(?<![\w-])[A-Z]{2,5}-\d{2,3}[A-Z]?\b")
DEPENDENCY = re.compile(
    r"\b(affected|affects?|downstream|depends? on|relies on|rely on|impact)\b", re.IGNORECASE
)
WORK_ORDER = re.compile(r"\b(work orders?|maintenance history|open jobs?)\b", re.IGNORECASE)

TABLES = {
    "assets": ("tag", "description", "asset_class", "location", "criticality"),
    "asset_links": ("source", "target", "relation"),
    "work_orders": ("work_order", "tag", "opened_on", "closed_on", "status", "summary"),
}


class Asset(BaseModel):
    tag: str
    description: str
    asset_class: str
    location: str
    criticality: str


class WorkOrder(BaseModel):
    work_order: str
    tag: str
    opened_on: str
    closed_on: str
    status: str
    summary: str


class AssetContext(BaseModel):
    asset: Asset
    downstream: list[Asset]
    work_orders: list[WorkOrder]


def find_tags(text: str) -> list[str]:
    """Return the equipment and room tags in a text, once each, in order."""
    return list(dict.fromkeys(TAG.findall(text.upper())))


def load_records(store: Store, folder: Path) -> dict[str, int]:
    """Replace the register with the CSV files in one transaction."""
    counts = {}
    with store.connect() as db:
        for table in reversed(TABLES):
            db.execute(f"DELETE FROM {table}")  # noqa: S608 - fixed table names
        for table, columns in TABLES.items():
            with (folder / f"{table}.csv").open(encoding="utf-8", newline="") as file:
                rows = [tuple(row[c] for c in columns) for row in csv.DictReader(file)]
            marks = ", ".join("?" * len(columns))
            db.executemany(
                f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({marks})",  # noqa: S608
                rows,
            )
            counts[table] = len(rows)
    return counts


def asset_context(store: Store, tag: str) -> AssetContext | None:
    with store.connect() as db:
        row = db.execute("SELECT * FROM assets WHERE tag = ?", (tag,)).fetchone()
        if row is None:
            return None
        return AssetContext(
            asset=Asset(**dict(row)),
            downstream=_downstream(db, tag),
            work_orders=[
                WorkOrder(**dict(order))
                for order in db.execute(
                    "SELECT * FROM work_orders WHERE tag = ? ORDER BY opened_on DESC", (tag,)
                )
            ],
        )


def _downstream(db: sqlite3.Connection, tag: str) -> list[Asset]:
    # UNION, unlike UNION ALL, drops repeats, so a loop in the data cannot run forever.
    rows = db.execute(
        "WITH RECURSIVE reach (tag) AS ("
        "  SELECT target FROM asset_links WHERE source = ?"
        "  UNION SELECT l.target FROM asset_links l JOIN reach r ON l.source = r.tag"
        ") SELECT a.* FROM assets a JOIN reach USING (tag) WHERE a.tag <> ? ORDER BY a.tag",
        (tag, tag),
    )
    return [Asset(**dict(row)) for row in rows]


def answer_from_records(store: Store, question: str) -> Answer | None:
    """Answer a dependency or work-order question about one known asset, or return None."""
    tags = find_tags(question)
    if len(tags) != 1 or (context := asset_context(store, tags[0])) is None:
        return None
    asset = context.asset
    if WORK_ORDER.search(question):
        section = "Work orders"
        orders = context.work_orders
        if re.search(r"\bopen\b", question, re.IGNORECASE):
            orders = [order for order in orders if order.status == "open"]
        lines = [f"{o.work_order} ({o.status}, opened {o.opened_on}): {o.summary}" for o in orders]
        text = (
            f"{asset.tag} has {len(lines)} matching work order(s) [1]:\n" + "\n".join(lines)
            if lines
            else f"The register has no matching work orders for {asset.tag} [1]."
        )
    elif DEPENDENCY.search(question):
        section = "Asset dependencies"
        lines = [
            f"{a.tag}, {a.description} ({a.criticality} criticality)" for a in context.downstream
        ]
        text = (
            f"{len(lines)} asset(s) are downstream of {asset.tag} [1]:\n" + "\n".join(lines)
            if lines
            else f"The register lists nothing downstream of {asset.tag} [1]."
        )
    else:
        return None
    citation = Citation(
        number=1,
        doc_id="Equipment register",
        title=asset.description,
        revision=None,
        section=section,
        text="\n".join(lines) or "No matching records",
    )
    return Answer(
        outcome="answered",
        text=text,
        citations=[citation],
        method="records",
        resolved_question=question,
    )
