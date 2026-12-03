import pytest

from loader import clean_text, load_documents


def test_remove_extra_spaces():
    text = "Кешбэк    начисляется   после покупки."

    result = clean_text(text)

    assert result == "Кешбэк начисляется после покупки."


def test_remove_empty_lines():
    text = "Первая строка\n\n\nВторая строка"

    result = clean_text(text)

    assert result == "Первая строка\nВторая строка"


def test_normalize_text():
    text = "  Первая\tстрока\r\n\r\n  Вторая строка  "

    result = clean_text(text)

    assert result == "Первая строка\nВторая строка"


def test_load_documents(tmp_path):
    file = tmp_path / "cashback.txt"
    file.write_text("Правила   кешбэка", encoding="utf-8")

    documents = load_documents(tmp_path)

    assert len(documents) == 1
    assert documents[0].document_id == "cashback"
    assert documents[0].source == "cashback.txt"
    assert documents[0].text == "Правила кешбэка"


def test_skip_empty_documents(tmp_path):
    file = tmp_path / "empty.txt"
    file.write_text("  \n\n  ", encoding="utf-8")

    documents = load_documents(tmp_path)

    assert len(documents) == 0


def test_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "missing")


def test_ignore_non_text_files(tmp_path):
    file = tmp_path / "example.csv"
    file.write_text("id,name", encoding="utf-8")

    documents = load_documents(tmp_path)

    assert len(documents) == 0