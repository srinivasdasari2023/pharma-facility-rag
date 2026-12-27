# Project status

**Version 0.1.0, 27 December 2026.** A working portfolio project. It is not deployed anywhere.

| Area | State |
|---|---|
| Ingestion of Markdown and PDF | Working and tested. Scanned PDFs are not supported |
| Search with access and revision filters | Working, tested and measured |
| Quoted answers | Working, tested and measured |
| Answers from a language model | Working. Measured with one local model, Qwen3 1.7B |
| Equipment register | Working and tested on sample data |
| API, web page and command line | Working and tested. The web page was checked by hand in Chromium |
| Container image | Built and run locally; CI builds it and asks it a question |
| Load and speed | Not measured |
| Use with real plant documents | Not tried |

80 automated tests cover 93 % of the code, counting branches. They pass on Python 3.12 and 3.13.

Known failures are listed in the [evaluation](docs/EVALUATION.md#known-failures), and planned work
in the [roadmap](ROADMAP.md).
