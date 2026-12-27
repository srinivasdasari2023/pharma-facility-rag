"""Command line: fetch the model, build the index, ask, evaluate and serve."""

import argparse
import sys
from pathlib import Path

from facility_rag.config import Principal, get_settings
from facility_rag.ingestion.loader import DocumentError
from facility_rag.ingestion.pipeline import ingest
from facility_rag.records import load_records
from facility_rag.retrieval.embeddings import MiniLMEmbedder, fetch_model
from facility_rag.service import build_service
from facility_rag.store import Store


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="facility-rag", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch-model", help="download the embedding model (83 MB)")
    commands.add_parser("ingest", help="bring the index in line with the data folder")
    ask = commands.add_parser("ask", help="ask one question")
    ask.add_argument("question")
    ask.add_argument("--group", action="append", help="document group to read (default: general)")
    evaluate = commands.add_parser("evaluate", help="measure retrieval and answers")
    evaluate.add_argument("--questions", type=Path, default=Path("eval/questions.jsonl"))
    evaluate.add_argument("--output", type=Path, help="write the results as JSON")
    evaluate.add_argument("--check", type=Path, help="fail if a result is below this JSON file")
    serve = commands.add_parser("serve", help="run the API and web page")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    settings = get_settings()

    if args.command == "fetch-model":
        fetch_model(settings.model_dir)
        print(f"Model ready in {settings.model_dir}")
    elif args.command == "ingest":
        store = Store(settings.database)
        try:
            report = ingest(store, MiniLMEmbedder(settings.model_dir), settings.documents_dir)
        except DocumentError as error:
            print(f"Nothing was changed. {error}", file=sys.stderr)
            return 1
        counts = load_records(store, settings.records_dir)
        print(
            f"Documents: {len(report.added)} added, {len(report.updated)} updated, "
            f"{len(report.removed)} removed, {len(report.unchanged)} unchanged"
        )
        print("Records: " + ", ".join(f"{n} {name}" for name, n in counts.items()))
    elif args.command == "ask":
        principal = Principal(user="cli", groups=frozenset(args.group or ["general"]))
        answer = build_service(settings).ask(args.question, principal)
        print(answer.text)
        for c in answer.citations:
            revision = f" rev {c.revision}" if c.revision else ""
            print(f"  [{c.number}] {c.doc_id}{revision}, {c.section}")
        for note in answer.notes:
            print(f"  Note: {note}")
    elif args.command == "evaluate":
        from facility_rag.evaluation import run

        return run(build_service(settings), args.questions, args.output, args.check)
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("facility_rag.api:create_app", factory=True, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
