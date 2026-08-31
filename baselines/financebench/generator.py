"""Grounded Ollama generation for the non-private FinanceBench baseline."""

from __future__ import annotations

from baselines.financebench.config import FinanceBenchBaselineConfig


def build_context(chunks: list[dict], max_chars_per_chunk: int) -> str:
    """Format plaintext retrieved chunks with source/page provenance."""
    sections: list[str] = []
    for chunk in chunks:
        metadata = chunk.get("metadata", {})
        source = metadata.get("source_document_id", chunk.get("document_id", "unknown"))
        page = metadata.get("page", "unknown")
        section = metadata.get("section")
        label = f"[source={source}; page={page}" + (f"; section={section}" if section else "") + "]"
        text = str(chunk["text"])
        if len(text) > max_chars_per_chunk:
            text = text[:max_chars_per_chunk] + " […truncated…]"
        sections.append(f"{label}\n{text}")
    return "\n\n".join(sections)


class FinanceBenchGenerator:
    """Local Ollama answer generator; retrieved text remains plaintext by design."""

    def __init__(self, configuration: FinanceBenchBaselineConfig, chain=None) -> None:
        self.configuration = configuration
        self.chain = chain or self._build_chain()

    def answer(self, question: str, context_docs: list[dict]) -> str:
        context = build_context(context_docs, self.configuration.max_chars_per_chunk)
        if not context:
            return "I don't know."
        return str(self.chain.invoke({"question": question, "context": context})).strip()

    def _build_chain(self):
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import PromptTemplate
        from langchain_ollama import ChatOllama

        prompt = PromptTemplate(
            template="""Answer the financial question using only the supplied filing excerpts.
Give a concise answer. If the answer needs arithmetic, calculate only from numbers
in the excerpts. If the excerpts do not support an answer, say \"I don't know.\"

Filing excerpts:
{context}

Question: {question}
Answer:""",
            input_variables=["context", "question"],
        )
        model = ChatOllama(
            model=self.configuration.generator_model,
            temperature=self.configuration.generator_temperature,
            num_predict=self.configuration.generator_num_predict,
            num_ctx=self.configuration.generator_num_ctx,
        )
        return prompt | model | StrOutputParser()
