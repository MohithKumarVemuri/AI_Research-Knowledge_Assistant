from src.ml.dataset_prep import generate_synthetic_dataset, CATEGORIES


def test_dataset_covers_all_categories():
    rows = generate_synthetic_dataset(samples_per_category=5)
    labels = {label for _, label in rows}
    assert labels == set(CATEGORIES)


def test_dataset_row_count():
    rows = generate_synthetic_dataset(samples_per_category=10)
    assert len(rows) == 10 * len(CATEGORIES)


def test_dataset_rows_are_nonempty_text():
    rows = generate_synthetic_dataset(samples_per_category=3)
    for text, label in rows:
        assert isinstance(text, str) and len(text) > 0
        assert label in CATEGORIES
