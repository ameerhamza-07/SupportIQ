
import pytest

from backend.services.lexical_search import (
    tokenize,
    BM25Index
)

from backend.services.rank_fusion import (
    reciprocal_rank_fusion
)

from backend.services.retrieval_evaluation import (
    evaluate_relevance
)

from backend.services.knowledge_retrieval import (
    prepare_filters,
    retrieve_knowledge
)


@pytest.fixture
def bm25_index():

    return BM25Index([

        "Approved refunds take seven business days.",

        "Customers can recover their account password.",

        "Payment failures require transaction verification."
    ])


def test_tokenization():

    assert tokenize("Refund, UPI!") == [

        "refund",

        "upi"
    ]


def test_bm25_relevant_document(bm25_index):

    results = bm25_index.search(

        "refunds",

        top_k=3
    )

    assert results[0]["index"] == 0

    assert results[0]["score"] > 0


def test_bm25_unknown_terms(bm25_index):

    assert bm25_index.search(

        "xyzunknownterm"

    ) == []


def test_bm25_filter(bm25_index):

    results = bm25_index.search(

        "refunds",

        eligible_indices=[1, 2]
    )

    assert results == []


def test_bm25_empty_corpus():

    with pytest.raises(ValueError):

        BM25Index([])


def test_bm25_invalid_parameters():

    with pytest.raises(ValueError):

        BM25Index(

            ["Refund policy."],

            k1=-1
        )


def test_bm25_invalid_top_k(bm25_index):

    with pytest.raises(ValueError):

        bm25_index.search(

            "refunds",

            top_k=0
        )


def test_bm25_empty_filter(bm25_index):

    assert bm25_index.search(

        "refunds",

        eligible_indices=[]

    ) == []


def make_result(point_id, score):

    return {

        "id": point_id,

        "score": score,

        "payload": {

            "text": f"Document {point_id}"
        }
    }


def test_rrf_ranking():

    results = reciprocal_rank_fusion({

        "dense": [

            make_result("A", 0.9),

            make_result("B", 0.8),

            make_result("C", 0.7)
        ],

        "lexical": [

            make_result("B", 4.0),

            make_result("C", 3.0),

            make_result("A", 2.0)
        ]
    })

    assert [

        result["id"]

        for result in results

    ] == ["B", "A", "C"]


def test_rrf_preserves_component_scores():

    results = reciprocal_rank_fusion({

        "dense": [
            make_result("A", 0.8)
        ],

        "lexical": [
            make_result("A", 3.5)
        ]
    })

    assert results[0]["component_scores"] == {

        "dense": 0.8,

        "lexical": 3.5
    }


def test_rrf_empty_rankings():

    assert reciprocal_rank_fusion({

        "dense": [],

        "lexical": []
    }) == []


def test_rrf_duplicate_ids():

    with pytest.raises(ValueError):

        reciprocal_rank_fusion({

            "dense": [

                make_result("A", 0.8),

                make_result("A", 0.7)
            ]
        })


def test_rrf_missing_document():

    results = reciprocal_rank_fusion({

        "dense": [
            make_result("A", 0.8)
        ],

        "lexical": []
    })

    assert results[0]["score"] == pytest.approx(

        1 / 61
    )


def test_relevance_metrics():

    metrics = evaluate_relevance(

        ["A", "X", "B"],

        {"A", "B", "C"},

        k=3
    )

    assert metrics["precision"] == pytest.approx(2 / 3)

    assert metrics["recall"] == pytest.approx(2 / 3)

    assert metrics["hit"] == 1

    assert metrics["reciprocal_rank"] == 1


def test_relevance_no_hits():

    metrics = evaluate_relevance(

        ["X", "Y"],

        {"A"},

        k=2
    )

    assert all(

        value == 0

        for value in metrics.values()
    )


def test_relevance_perfect_ndcg():

    metrics = evaluate_relevance(

        ["A", "B", "X"],

        {"A", "B"},

        k=3
    )

    assert metrics["ndcg"] == pytest.approx(1.0)


def test_relevance_empty_ground_truth():

    with pytest.raises(ValueError):

        evaluate_relevance(

            ["A"],

            set()
        )


def test_default_version_filter():

    assert prepare_filters() == {

        "document_version": "1.0.0"
    }


def test_category_filter():

    assert prepare_filters({

        "category": "REFUND"

    }) == {

        "category": "REFUND",

        "document_version": "1.0.0"
    }


def test_invalid_filter():

    with pytest.raises(ValueError):

        prepare_filters({

            "unknown_field": "value"
        })


def test_invalid_version():

    with pytest.raises(ValueError):

        prepare_filters({

            "document_version": "0.1.0"
        })


def test_empty_query():

    with pytest.raises(ValueError):

        retrieve_knowledge("   ")


def test_invalid_retrieval_mode():

    with pytest.raises(ValueError):

        retrieve_knowledge(

            "Refund",

            mode="unknown"
        )


def test_invalid_candidate_pool():

    with pytest.raises(ValueError):

        retrieve_knowledge(

            "Refund",

            top_k=5,

            candidate_k=3
        )


def test_hybrid_service(monkeypatch):

    monkeypatch.setattr(

        "backend.services.knowledge_retrieval.retrieve_dense",

        lambda *args, **kwargs: [

            make_result("A", 0.8),

            make_result("B", 0.7)
        ]
    )

    monkeypatch.setattr(

        "backend.services.knowledge_retrieval.retrieve_lexical",

        lambda *args, **kwargs: [

            make_result("B", 3.5)
        ]
    )

    results = retrieve_knowledge(

        "Refund",

        mode="hybrid",

        top_k=2
    )

    assert results[0]["id"] == "B"

    assert results[0]["score_type"] == "rrf"
