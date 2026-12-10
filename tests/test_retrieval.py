"""Deterministic unit tests for lexical TF-IDF RAG and grounded generation (retrieval.py).

All LLM generation tests use mocked responses; zero live Gemini API quota is consumed.
"""

from typing import Any

from langchain_core.messages import AIMessage

import retrieval


class FakeGenerationLLM:
    """Minimal mock LLM for deterministic grounded-generation tests."""

    def __init__(self, reply_text: str) -> None:
        self.reply_text = reply_text
        self.calls: list[Any] = []

    def invoke(self, messages: Any) -> AIMessage:
        self.calls.append(messages)
        return AIMessage(content=self.reply_text)


def test_retrieve_relevant_refund_policies_and_mandatory_threshold() -> None:
    results = retrieval.retrieve_refund_policies("What is the return window for delivered items?", top_k=3)

    assert len(results) >= 1
    doc_ids = [doc["doc_id"] for doc in results]
    # Return window policy must rank first and mandatory INR 2,000 rule must be included
    assert doc_ids[0] == "POL-02"
    assert "POL-07" in doc_ids

    top_meta = results[0]["metadata"]
    assert top_meta["source_file"] == "data/refund_policy.json"
    assert top_meta["policy_id"] == "POL-02"
    assert top_meta["policy_source"] == "prototype_assumption"

    pol_07 = next(doc for doc in results if doc["doc_id"] == "POL-07")
    assert pol_07["metadata"]["policy_source"] == "original_case_study"


def test_retrieve_relevant_products_and_ranking_behavior() -> None:
    results = retrieval.retrieve_products("SoundWave Wireless Earbuds battery life warranty", top_k=3)

    assert len(results) >= 1
    assert results[0]["doc_id"] == "PROD-101"
    assert results[0]["metadata"]["source_file"] == "data/products.json"
    assert results[0]["metadata"]["product_id"] == "PROD-101"
    assert results[0]["metadata"]["category"] == "Audio"

    # Verify descending score ranking
    scores = [doc["score"] for doc in results]
    assert scores == sorted(scores, reverse=True)


def test_exact_product_id_lookup_ranks_first() -> None:
    results = retrieval.retrieve_products("Tell me about PROD-104", top_k=3)

    assert len(results) >= 1
    assert results[0]["doc_id"] == "PROD-104"
    assert results[0]["title"] == "PulseFit Smartwatch S3"
    assert results[0]["score"] == 1.0


def test_empty_irrelevant_and_unknown_product_queries_return_empty() -> None:
    for empty_q in ("", "   ", "\n"):
        assert retrieval.retrieve_products(empty_q) == []
        assert retrieval.retrieve_refund_policies(empty_q) == []

    # Completely irrelevant query must not return arbitrary docs
    assert retrieval.retrieve_products("What is the weather on Mars tomorrow?") == []
    assert retrieval.retrieve_refund_policies("What is the weather on Mars tomorrow?") == []

    # Unknown product must not match unrelated catalog entries
    unknown_results = retrieval.retrieve_products(
        "Does ShopKart sell the AeroWash Ultrasonic Washing Machine warranty?"
    )
    assert unknown_results == []


def test_grounded_generation_separates_sources_and_skips_llm_when_no_context() -> None:
    # No context retrieved -> must NOT call Gemini
    fake_llm = FakeGenerationLLM("Should never be called")
    no_ctx = retrieval.generate_grounded_response(
        "Tell me about Quantum Toaster X900", [], llm=fake_llm
    )
    assert no_ctx["llm_called"] is False
    assert no_ctx["grounded"] is False
    assert no_ctx["sources"] == []
    assert len(fake_llm.calls) == 0

    # Valid grounded generation with verified source citation
    docs = retrieval.retrieve_products("PulseFit Smartwatch S3 warranty", top_k=2)
    valid_llm = FakeGenerationLLM(
        "The PulseFit Smartwatch S3 (PROD-104) comes with a 1 year manufacturer warranty."
    )
    grounded = retrieval.generate_grounded_response(
        "What is the warranty on PulseFit Smartwatch S3?", docs, llm=valid_llm
    )
    assert grounded["llm_called"] is True
    assert grounded["grounded"] is True
    assert "PROD-104" in grounded["sources"]
    assert grounded["cited_sources"] == ["PROD-104"]
    assert grounded["invalid_citations"] == []
    assert grounded["retrieved_documents"] == docs
    assert "untrusted text" in valid_llm.calls[0][1].content.lower()


def test_grounded_generation_blocks_unsupported_source_citations() -> None:
    docs = retrieval.retrieve_products("PROD-101", top_k=1)
    assert [d["doc_id"] for d in docs] == ["PROD-101"]

    hallucinating_llm = FakeGenerationLLM(
        "According to PROD-101 and PROD-999, this comes with a lifetime warranty."
    )
    result = retrieval.generate_grounded_response(
        "What warranty does PROD-101 have?", docs, llm=hallucinating_llm
    )

    assert result["llm_called"] is True
    assert result["grounded"] is False
    assert result["invalid_citations"] == ["PROD-999"]
    assert "PROD-999" not in result["sources"]
