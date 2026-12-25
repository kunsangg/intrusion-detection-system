import pytest

from intrusion_detection import data, models


@pytest.mark.parametrize("algorithm", models.ALGORITHMS)
def test_algorithm_learns_and_handles_unseen_services(data_dir, algorithm):
    train = data.load(data_dir / data.TRAIN_FILE)
    test = data.load(data_dir / data.TEST_FILE)
    pipeline = models.build(algorithm).fit(
        train[data.FEATURES], data.targets(train["label"], "family")
    )
    known = test[test["label"].isin(train["label"])]
    assert pipeline.score(known[data.FEATURES], data.targets(known["label"], "family")) > 0.9

    unseen = test[data.FEATURES].head(3).assign(service="brand_new_service")
    assert len(pipeline.predict(unseen)) == 3
