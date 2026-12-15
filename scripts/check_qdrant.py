
import json

from backend.services.qdrant_client import (

    check_qdrant_connection,

    close_qdrant_client,

    QdrantConfigurationError,

    QdrantConnectionError
)


def main():

    try:

        result = check_qdrant_connection()

        print(

            json.dumps(

                result,

                indent=4
            )
        )

        return 0

    except (

        QdrantConfigurationError,

        QdrantConnectionError

    ) as error:

        print(
            f"Qdrant health check failed: {error}"
        )

        return 1

    finally:

        close_qdrant_client()


if __name__ == "__main__":

    raise SystemExit(
        main()
    )
