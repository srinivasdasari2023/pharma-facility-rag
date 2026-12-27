# Roadmap

Nothing on this page is built yet.

## Next

- **Better refusals.** The similarity threshold turns away some questions that the documents
  answer. Test a reranker on the development questions.
- **Tell similar systems apart.** WFI and purified water procedures are easy to confuse. Use the
  equipment register to prefer documents about the system named in the question.
- **Harder evaluation.** Questions written by someone who did not write the documents.

## Later

- PostgreSQL with pgvector, for more than one server.
- Sign-in with Microsoft Entra ID, with document groups taken from directory groups.
- A tamper-evident audit log.
- Tables and scanned pages in PDFs.
- Deployment to Azure Container Apps with infrastructure as code.
