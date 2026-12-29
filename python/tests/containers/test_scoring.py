"""Tests for compute_balanced_weights and f1_score."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest

from vassi.containers.scoring import compute_balanced_weights, f1_score


class TestComputeBalancedWeights:
    def test_uniform_distribution(self) -> None:
        y = np.array([0, 0, 1, 1], dtype=np.uint8)
        weights = compute_balanced_weights(y, n_categories=2)
        assert weights.shape == (4,)
        assert weights.dtype == np.float64
        np.testing.assert_array_almost_equal(weights, weights[0])

    def test_imbalanced_distribution(self) -> None:
        y = np.array([0, 0, 0, 1], dtype=np.uint8)
        weights = compute_balanced_weights(y, n_categories=2)
        assert weights.shape == (4,)
        assert weights[3] > weights[0]

    def test_a_gap_weights_like_any_other_unsampled_category(self) -> None:
        """An unsampled category divides no weight, wherever its code sits.

        Both arrays leave one of four categories undrawn and carry two samples
        of each of the other three, so both divide by the same count.
        """
        unsampled_top_code = np.array([0, 0, 1, 1, 2, 2], dtype=np.uint8)
        unsampled_middle_code = np.array([0, 0, 2, 2, 3, 3], dtype=np.uint8)
        expected = compute_balanced_weights(unsampled_top_code, n_categories=4)
        weights = compute_balanced_weights(unsampled_middle_code, n_categories=4)
        np.testing.assert_array_equal(weights, expected)
        np.testing.assert_allclose(weights, 0.75)

    def test_absent_top_category_uses_the_declared_count(self) -> None:
        """A fold that never draws the top code weights against the full space.

        Deriving the count from the labels would divide by two here, and
        nothing about the label array would reveal that it had.
        """
        y = np.array([0, 1, 1, 1], dtype=np.uint8)
        weights = compute_balanced_weights(y, n_categories=3)
        np.testing.assert_allclose(weights, [4 / 3, 4 / 9, 4 / 9, 4 / 9])
        divided_by_the_observed_count = compute_balanced_weights(y, n_categories=2)
        assert not np.allclose(weights, divided_by_the_observed_count)

    def test_code_at_or_above_n_categories_raises(self) -> None:
        y = np.array([0, 1, 2], dtype=np.uint8)
        with pytest.raises(ValueError, match=r"code 2.*\[0, 2\)"):
            _ = compute_balanced_weights(y, n_categories=2)

    def test_n_categories_is_keyword_only(self) -> None:
        y = np.array([0, 1, 1, 1], dtype=np.uint8)
        with pytest.raises(TypeError):
            _ = compute_balanced_weights(y, 3)  # pyright: ignore[reportCallIssue]

    def test_n_categories_is_required(self) -> None:
        y = np.array([0, 1, 1, 1], dtype=np.uint8)
        with pytest.raises(TypeError):
            _ = compute_balanced_weights(y)  # pyright: ignore[reportCallIssue]

    def test_n_categories_below_one_raises(self) -> None:
        y = np.array([0, 1, 1, 1], dtype=np.uint8)
        for count in (0, -1):
            with pytest.raises(ValueError, match="n_categories must be at least 1"):
                _ = compute_balanced_weights(y, n_categories=count)

    def test_int64_labels_accepted(self) -> None:
        """The label array a classifier's ``fit`` receives carries int64 codes.

        A classifier that resamples inside ``fit`` must recompute its weights
        from the resampled labels, so it hands that array straight back here.
        """
        codes = [0, 1, 1, 1, 2, 2, 2, 2, 2, 2]
        expected = compute_balanced_weights(
            np.array(codes, dtype=np.uint8), n_categories=3
        )
        weights = compute_balanced_weights(
            np.array(codes, dtype=np.int64), n_categories=3
        )
        np.testing.assert_array_equal(weights, expected)

    def test_every_integer_dtype_accepted(self) -> None:
        codes = [0, 1, 1, 1]
        expected = compute_balanced_weights(
            np.array(codes, dtype=np.uint8), n_categories=2
        )
        for name in ("int8", "uint16", "int16", "uint32", "int32", "uint64", "int64"):
            weights = compute_balanced_weights(
                np.array(codes, dtype=name), n_categories=2
            )
            np.testing.assert_array_equal(weights, expected, err_msg=name)

    def test_non_contiguous_input_accepted(self) -> None:
        strided = np.array([0, 9, 1, 9, 1, 9, 1, 9], dtype=np.int32)[::2]
        assert not strided.flags["C_CONTIGUOUS"]
        expected = compute_balanced_weights(
            np.array([0, 1, 1, 1], dtype=np.uint8), n_categories=2
        )
        np.testing.assert_array_equal(
            compute_balanced_weights(strided, n_categories=2), expected
        )

    def test_value_above_code_range_raises_value_error(self) -> None:
        y = np.array([0, 1, 300], dtype=np.int64)
        with pytest.raises(ValueError, match="300"):
            _ = compute_balanced_weights(y, n_categories=3)

    def test_negative_value_raises_value_error(self) -> None:
        y = np.array([0, 1, -1], dtype=np.int64)
        with pytest.raises(ValueError, match="-1"):
            _ = compute_balanced_weights(y, n_categories=3)

    def test_float_array_raises_type_error_naming_the_dtype(self) -> None:
        y = np.array([0.0, 1.0, 1.0], dtype=np.float64)
        with pytest.raises(TypeError, match="float64"):
            _ = compute_balanced_weights(y, n_categories=2)  # pyright: ignore[reportCallIssue, reportArgumentType]


type _Labels = np.ndarray[tuple[int, int], np.dtype[np.uint8 | np.float32]]

NAN = float("nan")
#: Two categories, three categories, and a target without a label.
LABELS: np.ndarray[tuple[int, int], np.dtype[np.float32]] = np.array(
    [[0, 2, NAN], [1, NAN, NAN], [1, 0, NAN], [NAN, 0, NAN], [1, NAN, NAN]],
    dtype=np.float32,
)


class TestWeightsOfSeveralTargets:
    def test_each_column_has_the_weights_of_its_labels(self) -> None:
        weights = compute_balanced_weights(LABELS, n_categories=[2, 3, 2])
        assert weights.shape == LABELS.shape
        assert weights.dtype == np.float64
        for column, n_categories in enumerate((2, 3)):
            labeled = ~np.isnan(LABELS[:, column])
            alone = compute_balanced_weights(
                LABELS[labeled, column].astype(np.uint8), n_categories=n_categories
            )
            np.testing.assert_array_equal(weights[labeled, column], alone)
            assert (weights[~labeled, column] == 0).all()

    def test_a_column_without_a_label_has_no_weight(self) -> None:
        weights = compute_balanced_weights(LABELS, n_categories=[2, 3, 2])
        np.testing.assert_array_equal(weights[:, 2], 0.0)

    @pytest.mark.parametrize("order", ["C", "F"])
    def test_every_form_of_the_arguments(self, order: Literal["C", "F"]) -> None:
        codes = np.array([[0, 1], [1, 1], [1, 0]], dtype=np.uint8)
        expected = compute_balanced_weights(codes, n_categories=[2, 2])
        assert expected.min() > 0
        forms: list[_Labels] = [codes.copy(order), codes.astype(np.float32, order)]
        for n_categories in ([2, 2], (2, 2)):
            for labels in (*forms, np.repeat(forms[1], 2, axis=0)[::2]):
                np.testing.assert_array_equal(
                    compute_balanced_weights(labels, n_categories=n_categories),
                    expected,
                )

    @pytest.mark.parametrize(
        ("n_categories", "problem"),
        [
            ([2, 3], "the length 2, but y has 3 columns: column 2 of y has no entry"),
            ([2, 3, 2, 4], "the length 4, but y has 3 columns: y has no column 3"),
            ([], "the length 0, but y has 3 columns: column 0 of y has no entry"),
        ],
    )
    def test_every_column_needs_a_number(
        self, n_categories: list[int], problem: str
    ) -> None:
        with pytest.raises(ValueError, match=f"^n_categories has {problem}$"):
            _ = compute_balanced_weights(LABELS, n_categories=n_categories)

    def test_an_invalid_number_names_the_column(self) -> None:
        expected = r"^n_categories\[1\] must be at least 1, got 0$"
        with pytest.raises(ValueError, match=expected):
            _ = compute_balanced_weights(LABELS, n_categories=[2, 0, 2])
        with pytest.raises(TypeError, match="^argument 'n_categories': "):
            _ = compute_balanced_weights(LABELS, n_categories="two")  # pyright: ignore[reportCallIssue, reportArgumentType]

    @pytest.mark.parametrize(
        ("label", "problem"),
        [
            (2.0, r"y contains category code 2, .* 2 categories"),
            (0.5, r"the label 0.5 is no category code"),
            (-1.0, r"the label -1 is no category code"),
        ],
    )
    def test_an_invalid_label_names_the_column(
        self, label: float, problem: str
    ) -> None:
        labels = LABELS.copy()
        labels[0, 2] = label
        with pytest.raises(ValueError, match=f"^column 2: {problem}"):
            _ = compute_balanced_weights(labels, n_categories=[2, 3, 2])

    def test_labels_without_rows_raise(self) -> None:
        with pytest.raises(ValueError, match="^y must not be empty$"):
            _ = compute_balanced_weights(LABELS[:0], n_categories=[2, 3, 2])

    def test_the_labels_and_the_numbers_have_to_fit(self) -> None:
        matrix = "y must be a 2-D array of dtype uint8 or float32, got a "
        integers = np.zeros((5, 1), dtype=np.int64)
        for labels, got in ((LABELS[:, 0], "1-D"), (integers, "2-D")):
            with pytest.raises(TypeError, match=f"^{matrix}{got} array"):
                _ = compute_balanced_weights(labels, n_categories=[2])  # pyright: ignore[reportCallIssue, reportArgumentType]
        a_list = (
            "n_categories must be a list with the number of categories of each column"
        )
        for matrix in (LABELS, integers):
            with pytest.raises(TypeError, match=f"^y must be a 1-D .* {a_list}$"):
                _ = compute_balanced_weights(matrix, n_categories=2)  # pyright: ignore[reportCallIssue, reportArgumentType]


#: An annotation and a prediction that agree on half the rows of categories 0
#: and 1, with category 2 absent from both sides.
ABSENT_CATEGORY_TRUE = np.array([0, 0, 1, 1], dtype=np.uint8)
ABSENT_CATEGORY_PRED = np.array([0, 1, 1, 0], dtype=np.uint8)


class TestF1Score:
    def test_perfect_predictions(self) -> None:
        y_true = np.array([0, 0, 1, 1, 2, 2], dtype=np.uint8)
        y_pred = np.array([0, 0, 1, 1, 2, 2], dtype=np.uint8)
        scores = f1_score(y_true, y_pred, 3)
        assert scores.shape == (3,)
        assert scores.dtype == np.float64
        np.testing.assert_array_almost_equal(scores, [1.0, 1.0, 1.0])

    def test_wrong_predictions(self) -> None:
        y_true = np.array([0, 0, 1, 1], dtype=np.uint8)
        y_pred = np.array([1, 1, 0, 0], dtype=np.uint8)
        scores = f1_score(y_true, y_pred, 2)
        assert scores.shape == (2,)
        np.testing.assert_array_almost_equal(scores, [0.0, 0.0])

    def test_out_of_range_true_code_raises_value_error(self) -> None:
        y_true = np.array([0, 1, 255], dtype=np.uint8)
        y_pred = np.array([0, 1, 2], dtype=np.uint8)
        with pytest.raises(ValueError, match=r"y_true.*code 255.*\[0, 12\)"):
            _ = f1_score(y_true, y_pred, 12)

    def test_out_of_range_predicted_code_raises_value_error(self) -> None:
        y_true = np.array([0, 1, 2], dtype=np.uint8)
        y_pred = np.array([0, 1, 255], dtype=np.uint8)
        with pytest.raises(ValueError, match=r"y_pred.*code 255.*\[0, 12\)"):
            _ = f1_score(y_true, y_pred, 12)

    def test_highest_in_range_code_is_accepted(self) -> None:
        y = np.array([0, 2], dtype=np.uint8)
        np.testing.assert_array_equal(f1_score(y, y, 3), [1.0, 0.0, 1.0])

    def test_non_contiguous_input_accepted(self) -> None:
        rows = np.c_[ABSENT_CATEGORY_TRUE, ABSENT_CATEGORY_PRED]
        assert not rows[:, 0].flags.contiguous
        for step in (1, -1):
            np.testing.assert_array_equal(
                f1_score(rows[::step, 0], rows[::step, 1], 3), [0.5, 0.5, 0.0]
            )

    def test_an_absent_category_scores_zero_by_default(self) -> None:
        np.testing.assert_array_equal(
            f1_score(ABSENT_CATEGORY_TRUE, ABSENT_CATEGORY_PRED, 3), [0.5, 0.5, 0.0]
        )

    def test_an_absent_category_takes_the_requested_value(self) -> None:
        np.testing.assert_array_equal(
            f1_score(ABSENT_CATEGORY_TRUE, ABSENT_CATEGORY_PRED, 3, zero_division=1.0),
            [0.5, 0.5, 1.0],
        )

    def test_n_categories_below_one_raises(self) -> None:
        y = np.array([0, 0], dtype=np.uint8)
        for count in (0, -1):
            with pytest.raises(ValueError, match="n_categories must be at least 1"):
                _ = f1_score(y, y, count)


class TestF1ScoreDtypeErrors:
    def test_int64_codes_raise_type_error_naming_the_parameter(self) -> None:
        y_true = np.array([0, 1], dtype=np.int64)
        y_pred = np.array([0, 1], dtype=np.uint8)
        with pytest.raises(
            TypeError,
            match=(
                r"^y_true must be a 1-D array of dtype uint8, "
                r"got a 1-D array of dtype int64$"
            ),
        ):
            _ = f1_score(y_true, y_pred, 2)  # pyright: ignore[reportArgumentType]

    def test_the_second_array_is_named_as_y_pred(self) -> None:
        y_true = np.array([0, 1], dtype=np.uint8)
        y_pred = np.array([0.0, 1.0])
        with pytest.raises(
            TypeError,
            match=(
                r"^y_pred must be a 1-D array of dtype uint8, "
                r"got a 1-D array of dtype float64$"
            ),
        ):
            _ = f1_score(y_true, y_pred, 2)
