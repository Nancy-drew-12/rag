from unittest.mock import MagicMock

import pytest

from schemas import Chunk
from vector_store import upload_chunks


def make_chunk():
    return Chunk(
        chunk_id="test_doc_000",
        document_id="test_doc",
        source_name="test_doc.txt",
        text="Test document",
        chunk_index=0,
        start_char=0,
        end_char=13
    )


def test_insert_chunk():
    collection = MagicMock()
    collection.data.exists.return_value = False

    chunk = make_chunk()
    vector = [0.1] * 384

    inserted, updated = upload_chunks(
        collection,
        [chunk],
        [vector]
    )

    assert inserted == 1
    assert updated == 0

    collection.data.insert.assert_called_once()
    collection.data.replace.assert_not_called()


def test_update_chunk():
    collection = MagicMock()
    collection.data.exists.return_value = True

    inserted, updated = upload_chunks(
        collection,
        [make_chunk()],
        [[0.1] * 384]
    )

    assert inserted == 0
    assert updated == 1

    collection.data.replace.assert_called_once()
    collection.data.insert.assert_not_called()


def test_count_mismatch():
    collection = MagicMock()

    with pytest.raises(ValueError):
        upload_chunks(
            collection,
            [make_chunk()],
            []
        )


def test_same_uuid_on_reload():
    collection = MagicMock()

    collection.data.exists.side_effect = [
        False,
        True
    ]

    chunk = make_chunk()
    vector = [0.1] * 384

    upload_chunks(collection, [chunk], [vector])
    upload_chunks(collection, [chunk], [vector])

    insert_uuid = (
        collection.data.insert.call_args.kwargs["uuid"]
    )

    replace_uuid = (
        collection.data.replace.call_args.kwargs["uuid"]
    )

    assert insert_uuid == replace_uuid


def test_metadata_preserved():
    collection = MagicMock()
    collection.data.exists.return_value = False

    chunk = make_chunk()
    vector = [0.1] * 384

    upload_chunks(collection, [chunk], [vector])

    arguments = collection.data.insert.call_args.kwargs

    assert arguments["properties"] == chunk.model_dump()
    assert arguments["vector"] == vector