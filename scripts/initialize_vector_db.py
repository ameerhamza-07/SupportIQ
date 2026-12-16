
import json

from backend.services.vector_collections import (
    initialize_collections
)

from backend.services.qdrant_client import (
    close_qdrant_client
)


def main():

    try:

        results = initialize_collections()

        print(
            json.dumps(
                results,
                indent=4
            )
        )

        print(
            "SupportIQ vector database initialized."
        )

        return 0

    except Exception as error:

        print(

            "Database initialization failed:",

            type(error).__name__
        )

        return 1

    finally:

        close_qdrant_client()


if __name__ == "__main__":

    raise SystemExit(main())
