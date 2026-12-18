
from collections import defaultdict


def reciprocal_rank_fusion(
    rankings,
    top_k=5,
    rank_constant=60
):

    if type(top_k) is not int or top_k <= 0:
        raise ValueError("Invalid top_k.")

    if rank_constant <= 0:
        raise ValueError("Invalid rank constant.")

    scores = defaultdict(float)

    result_details = {}

    for method, results in rankings.items():

        seen_ids = set()

        for rank, result in enumerate(
            results,
            start=1
        ):

            point_id = str(result["id"])

            if point_id in seen_ids:
                raise ValueError(
                    "Duplicate ID within ranking."
                )

            seen_ids.add(point_id)

            scores[point_id] += (
                1 / (rank_constant + rank)
            )

            if point_id not in result_details:

                result_details[point_id] = {

                    "id": point_id,

                    "payload": result["payload"],

                    "component_ranks": {},

                    "component_scores": {}
                }

            result_details[point_id][
                "component_ranks"
            ][method] = rank

            result_details[point_id][
                "component_scores"
            ][method] = float(result["score"])

    ranked_ids = sorted(

        scores,

        key=lambda point_id: (
            -scores[point_id],
            point_id
        )

    )[:top_k]

    return [

        {
            **result_details[point_id],

            "rank": rank,

            "score": float(scores[point_id]),

            "score_type": "rrf"
        }

        for rank, point_id in enumerate(
            ranked_ids,
            start=1
        )
    ]
