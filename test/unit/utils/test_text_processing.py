#  Copyright 2026 EPAM Systems
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import json

import pytest

from app.utils import file_utils, log_preparation, text_processing
from test import get_fixture, read_file, read_file_lines


def test_delete_empty_lines():
    log = file_utils.read_file("test_res/test_logs", "reportportal-api.txt")
    expected = file_utils.read_file("test_res/test_logs", "reportportal-api-no-empty-lines.txt")

    assert text_processing.delete_empty_lines(log) == expected.rstrip("\n")


def test_filter_empty_lines():
    log = read_file_lines("test_res/test_logs", "reportportal-api.txt")
    expected = read_file_lines("test_res/test_logs", "reportportal-api-no-empty-lines.txt")

    assert text_processing.filter_empty_lines(log) == expected


@pytest.mark.parametrize(
    "text, max_line_length, min_line_length, expected_lines",
    [
        ("", 0, 0, 0),
        ("one line", 0, 0, 1),
        ("first\n\n  \nsecond", 0, 0, 2),
        ("a" * 300, 0, 0, 1),
        ("one line", 100, 0, 1),
        ("first\n\n  \nsecond", 100, 0, 2),
        ("a" * 100, 100, 0, 1),
        ("a" * 101, 100, 0, 2),
        ("a" * 300, 100, 0, 3),
        ("a" * 150 + "\n" + "b" * 10, 100, 0, 3),
        ("\n1\n2\n3", 100, 0, 3),
        ("\n1\n2\n3", 100, 12, 1),
        ("first\n\n  \nsecond", 100, 12, 1),
        ("first line\nsecond line\nthird line", 100, 12, 2),
        ("first line of error\nsecond line of error", 100, 12, 2),
        ("Error:\n" + "a" * 100, 100, 12, 2),
        ("a" * 150 + "\n" + "b" * 10, 100, 12, 3),
        ("short\n" * 30, 100, 12, 10),
    ],
)
def test_calculate_line_number(text, max_line_length, min_line_length, expected_lines):
    assert text_processing.calculate_line_number(text, max_line_length, min_line_length) == expected_lines


def test_calculate_line_number_default_min_line_length():
    assert text_processing.calculate_line_number("\n1\n2\n3", text_processing.LINE_LENGTH) == 1


def test_replace_datetimes_in_log_lines():
    log = read_file_lines("test_res/test_logs", "log_line_timestamps.txt")
    expected_log = read_file_lines("test_res/test_logs", "log_line_datetimes_replaced.txt")
    for i, line in enumerate(log):
        assert text_processing.replace_datetimes(line) == expected_log[i]


@pytest.mark.parametrize(
    "text, expected_text",
    [
        ("job_start_time: 2026-11-10 02:56:25.151538+00:00", "job_start_time: SPECIALDATETIME"),
        ("job_start_date: 2026-11-10", "job_start_date: SPECIALDATETIME"),
        ("started at 2026-11-10T02:56:25Z, done", "started at SPECIALDATETIME, done"),
        ("started at 2026-11-10T02:56:25.123+0300 done", "started at SPECIALDATETIME done"),
        ("on 2026-11-10 02:56 UTC", "on SPECIALDATETIME"),
        (
            "dates 10/11/2026 and 2026/11/10 and 10.11.2026",
            "dates SPECIALDATETIME and SPECIALDATETIME and SPECIALDATETIME",
        ),
        ("error [2026-11-10 02:56:25] failed", "error [SPECIALDATETIME] failed"),
        ("took 00:00:05.123", "took SPECIALDATETIME"),
        ("Error: first\n2026-11-10 02:56:25 second", "Error: first\nSPECIALDATETIME second"),
        ("2026-11-10 02:56:25 - Error at 2026-11-10 02:56:26", "SPECIALDATETIME - Error at SPECIALDATETIME"),
        ("24-03-02 03:46:05,366 started", "SPECIALDATETIME started"),
    ],
)
def test_replace_datetimes(text, expected_text):
    assert text_processing.replace_datetimes(text) == expected_text


@pytest.mark.parametrize(
    "text",
    [
        "Timeout 12:30",
        "version 1.2.3",
        "connect to localhost:8080",
        "ratio 1:2:3",
        "build 20261110",
        "id 2026-11-10-abc",
        "path /logs/2026-11-10/run.log",
        "file report_2026-11-10.txt",
        "versions 1.2.3 and 24-03-02",
    ],
)
def test_replace_datetimes_keeps_other_numbers(text):
    assert text_processing.replace_datetimes(text) == text


@pytest.mark.parametrize(
    "text, expected_text",
    [
        ("SPECIALDATETIME ERROR 1 --- [main] failed", "SPECIALDATETIME failed"),
        ("[SPECIALDATETIME] - INFO started", "SPECIALDATETIME started"),
        ("[SPECIALDATETIME] started", "[SPECIALDATETIME] started"),
        ("ERROR [main] failed at SPECIALDATETIME", "failed at SPECIALDATETIME"),
    ],
)
def test_remove_starting_prefix_after_datetime(text, expected_text):
    result = text_processing.remove_starting_log_level(text)
    result = text_processing.remove_starting_thread_id(result)
    result = text_processing.remove_starting_thread_name(result)
    assert result == expected_text


def test_replace_tokens_with_readable_text_datetime():
    assert (
        text_processing.replace_tokens_with_readable_text("failed at SPECIALDATETIME after SPECIALNUMBER s")
        == "failed at [EXCLUDED DATETIME] after [EXCLUDED NUMBER] s"
    )


def test_remove_starting_log_level():
    log = read_file_lines("test_res/test_logs", "log_line_no_timestamp.txt")
    expected_log = read_file_lines("test_res/test_logs", "log_line_no_log_level.txt")
    for i, line in enumerate(log):
        assert text_processing.remove_starting_log_level(line) == expected_log[i]


def test_remove_starting_thread_id():
    log = read_file_lines("test_res/test_logs", "log_line_no_log_level.txt")
    expected_log = read_file_lines("test_res/test_logs", "log_line_no_thread_id.txt")
    for i, line in enumerate(log):
        assert text_processing.remove_starting_thread_id(line) == expected_log[i]


def test_remove_starting_thread_namer():
    log = read_file_lines("test_res/test_logs", "log_line_no_thread_id.txt")
    expected_log = read_file_lines("test_res/test_logs", "log_line_no_thread_name.txt")
    for i, line in enumerate(log):
        assert text_processing.remove_starting_thread_name(line) == expected_log[i]


@pytest.mark.parametrize(
    "test_file, expected_file",
    [
        ("stacktraces/log_stacktrace_generated.txt", "stacktraces/log_stacktrace_prepared.txt"),
        ("stacktraces/log_stacktrace_generated_2.txt", "stacktraces/log_stacktrace_prepared_2.txt"),
        ("stacktraces/log_stacktrace_generated_3.txt", "stacktraces/log_stacktrace_prepared_3.txt"),
        ("log_locator_with_attribute.txt", "log_locator_with_attribute_prepared.txt"),
    ],
)
def test_remove_generated_parts(test_file, expected_file):
    log = read_file("test_res/test_logs", test_file)
    expected_log = read_file("test_res/test_logs", expected_file)
    assert text_processing.remove_generated_parts(log) == expected_log


def test_clean_from_brackets():
    log = read_file_lines("test_res/test_logs", "brackets_test.txt")
    expected_log = read_file_lines("test_res/test_logs", "brackets_test_results.txt")
    for i, line in enumerate(log):
        assert text_processing.clean_from_brackets(line) == expected_log[i]


@pytest.mark.parametrize(
    "message, expected_message",
    [
        ("\t \r\n ", "\n "),
        ("\r\n", "\n"),
        ("\n", "\n"),
        ("\u00a0\u00a0\u00a0\n", "\n"),
        ("\u00a0\r\n", "\n"),
    ],
)
def test_unify_line_endings(message, expected_message):
    assert text_processing.unify_line_endings(message) == expected_message


@pytest.mark.parametrize(
    "message, expected_message",
    [
        ("\t \r\n ", " \r\n"),
        ("\r\n", "\r\n"),
        ("\n", "\n"),
        ("\u00a0\u00a0\u00a0\n", "\n"),
        ("\u00a0\r\n", " \r\n"),
        ("\u00a0\u2000\u2001", " "),
        ("\u202f\u205f\u3000", " "),
        ("a\u202f\u205f\u3000b", "a b"),
        ("\u00a0\u00a0\u00a0\n\u00a0\u00a0\u00a0", "\n"),
    ],
)
def test_unify_spaces(message, expected_message):
    assert text_processing.unify_spaces(message) == expected_message


def test_remove_markdown_mode():
    log = read_file("test_res/test_logs/markdown", "markdown_at_log.txt")
    expected_log = read_file("test_res/test_logs/markdown", "markdown_at_log_prepared.txt")
    assert text_processing.remove_markdown_mode(log) == expected_log


@pytest.mark.parametrize(
    "test_file, expected_file",
    [
        ("separators/markdown_separator_log.txt", "separators/markdown_separator_log_prepared.txt"),
        ("separators/step_separator_log.txt", "separators/step_separator_log_prepared.txt"),
        ("separators/step_separator_equality_log.txt", "separators/step_separator_log_prepared.txt"),
        ("separators/step_separator_underscore_log.txt", "separators/step_separator_log_prepared.txt"),
        ("separators/fancy_separator_log.txt", "separators/fancy_separator_log_prepared.txt"),
    ],
)
def test_replace_code_separators(test_file, expected_file):
    log = read_file("test_res/test_logs", test_file)
    expected_log = read_file("test_res/test_logs", expected_file)
    assert text_processing.replace_code_separators(log) == expected_log


def test_remove_webdriver_auxiliary_info():
    log = read_file_lines("test_res/test_logs/webdriver", "webdriver_oneliners.txt")[0:-1]
    expected_log = read_file_lines("test_res/test_logs/webdriver", "webdriver_oneliners_prepared.txt")
    for i, line in enumerate(log):
        assert text_processing.remove_webdriver_auxiliary_info(line) == expected_log[i]


@pytest.mark.parametrize(
    "test_file, expected_file",
    [
        (
            "stacktraces/webdriver_selenide_stacktrace.txt",
            "stacktraces/webdriver_selenide_stacktrace_no_webdriver.txt",
        ),
    ],
)
def test_remove_webdriver_auxiliary_info_big(test_file, expected_file):
    log = read_file("test_res/test_logs", test_file)
    expected_log = read_file("test_res/test_logs", expected_file)
    assert text_processing.remove_webdriver_auxiliary_info(log) == expected_log


def test_find_test_methods_in_text():
    logs = json.loads(read_file("test_res/test_logs", "example_logs.json"))
    for log in logs:
        found = text_processing.find_test_methods_in_text(log["log"])
        # The order is the order of appearance in the text; the fixtures are unordered, so
        # compare the contents and assert separately that the result carries no duplicates.
        assert sorted(found) == sorted(log["expected_test_methods"])
        assert len(found) == len(set(found))


@pytest.mark.parametrize(
    "text, expected_test_methods",
    [
        ("at Object.<anonymous> (/build/tests/login.spec.ts:10:5)", ["login.spec.ts"]),
        ("at Context.eval (webpack:///./cypress/e2e/cart.cy.js:25:7)", ["cart.cy.js"]),
    ],
)
def test_find_test_methods_in_text_spec_files(text, expected_test_methods):
    assert text_processing.find_test_methods_in_text(text) == expected_test_methods


@pytest.mark.parametrize(
    "base_text, other_texts, expected_scores",
    [
        # Test identical texts
        (
            "org.openqa.selenium.TimeoutException: ErrorCodec.decode",
            ["org.openqa.selenium.TimeoutException: ErrorCodec.decode"],
            [(1.0, False)],
        ),
        # Test completely different exceptions
        (
            "org.openqa.selenium.TimeoutException",
            ["java.lang.NullPointerException"],
            [(0.11, False)],  # Should be low similarity
        ),
        # Test same exception type, different details
        (
            "org.openqa.selenium.TimeoutException: ErrorCodec.decode",
            ["org.openqa.selenium.TimeoutException: Different error"],
            [(0.71, False)],  # Should be moderate similarity (approximate)
        ),
        # Test empty strings
        ("", [""], [(0.0, True)]),
        # Test one empty string
        ("some text", [""], [(0.0, False)]),
        # Test multiple texts at once
        (
            "org.openqa.selenium.TimeoutException",
            [
                "org.openqa.selenium.TimeoutException",
                "java.lang.NullPointerException",
                "org.openqa.selenium.WebDriverException",
            ],
            [(1.0, False), (0.11, False), (0.60, False)],  # Expected approximate similarities
        ),
    ],
)
def test_calculate_text_similarity_basic_cases(base_text, other_texts, expected_scores):
    """Test basic text similarity calculation cases"""
    actual_scores = text_processing.calculate_text_similarity(base_text, other_texts)

    assert len(actual_scores) == len(expected_scores)

    for actual, expected in zip(actual_scores, expected_scores):
        assert actual.similarity == pytest.approx(expected[0], abs=0.01)
        assert actual.both_empty == expected[1]


@pytest.mark.parametrize(
    "text, expected_preprocessing_contains",
    [
        (
            "org.openqa.selenium.TimeoutException: ErrorCodec.decode(ErrorCodec.java:167)",
            ["timeout", "exception", "error", "codec", "decode"],
        ),
        (
            'AppiumBy.iOSNsPredicate: label CONTAINS[c] "Continue"',
            ["appium", "predicate", "label", "contains", "continue"],
        ),
        (
            "CamelCaseExample_with_snake_case",
            ["camel", "case", "example", "snake"],
        ),
        (
            "XMLHttpRequest.send()",
            ["xml", "http", "request", "send"],
        ),
        (
            "build_info: version: '4.33.0', revision: '2c6aaad03a'",
            ["build", "info", "version", "revision", "4", "33", "0"],
        ),
    ],
)
def test_preprocess_text_for_similarity(text, expected_preprocessing_contains):
    """Test text preprocessing for similarity calculation"""
    processed = " ".join(text_processing.preprocess_text_for_similarity(text))

    # Check that the processed text is lowercase
    assert processed == processed.lower()

    # Check that expected words are present in the processed text
    tokens = set(processed.split())
    for expected_word in expected_preprocessing_contains:
        assert expected_word in tokens

    # Check that no punctuation remains (except spaces)
    assert not any(char in processed for char in ".,;:!?()[]{}\"'")


@pytest.mark.parametrize(
    "base_text, other_texts",
    [
        # Test with numbers that should be normalized
        (
            "Error code 404: File not found at line 123",
            ["Error code 500: File not found at line 456"],
        ),
        # Test with URLs that should be normalized
        (
            "Failed to connect to https://api.example.com/v1/users",
            ["Failed to connect to https://api.example.com/v2/products"],
        ),
        # Test with file paths that should be normalized
        (
            "File not found: /path/to/file.java:150",
            ["File not found: /different/path/file.java:200"],
        ),
        # Test with special characters and mixed case
        (
            "MyClass.methodName() threw NullPointerException",
            ["MyClass.methodName() threw IllegalArgumentException"],
        ),
    ],
)
def test_calculate_text_similarity_edge_cases(base_text, other_texts):
    """Test text similarity calculation with edge cases"""
    actual_scores = text_processing.calculate_text_similarity(base_text, other_texts)

    # Basic validation
    assert len(actual_scores) == len(other_texts)

    for score in actual_scores:
        assert 0.0 <= score.similarity <= 1.0
        # For these edge cases, similarity should be moderate to high
        # since they have similar structure but different details
        assert score.similarity > 0.3  # Should have some similarity due to common words


def test_calculate_text_similarity_no_other_texts():
    """Test calculate_text_similarity with no other texts provided"""
    result = text_processing.calculate_text_similarity("base text", [])
    assert result == []


def test_calculate_text_similarity_appium_exceptions():
    """Test text similarity with appium exception files if available"""
    ios_exception = log_preparation.clean_message(
        file_utils.read_file("test_res/test_logs/stacktraces", "appium_ios_exception.txt")
    )
    android_exception = log_preparation.clean_message(
        file_utils.read_file("test_res/test_logs/stacktraces", "appium_android_exception.txt")
    )

    # Test overall similarity
    similarity_scores = text_processing.calculate_text_similarity(ios_exception, [android_exception])
    assert len(similarity_scores) == 1
    assert 0.0 <= similarity_scores[0].similarity <= 1.0

    # Test first line similarity
    ios_first_line = ios_exception.split("\n")[0]
    android_first_line = android_exception.split("\n")[0]
    first_line_scores = text_processing.calculate_text_similarity(ios_first_line, [android_first_line])
    assert len(first_line_scores) == 1
    assert 0.0 <= first_line_scores[0].similarity <= 1.0


@pytest.mark.parametrize(
    "base_text, other_texts, expected_length",
    [
        ("base", ["base text1"], 1),
        ("base", ["base text1", "base text2"], 2),
        ("base", ["base text1", "base text2", "base text3", "base text4 text5"], 4),
        ("base", [], 0),
    ],
)
def test_calculate_text_similarity_multiple_texts(base_text, other_texts, expected_length):
    """Test that calculate_text_similarity handles multiple texts correctly"""
    scores = text_processing.calculate_text_similarity(base_text, other_texts)
    assert len(scores) == expected_length

    for score in scores:
        assert 0.0 <= score.similarity <= 1.0


REQUEST_TEXT = (
    "new-string [TestNG-tests-SPECIALNUMBER] ERROR c.e.t.r.q.w.c.FailureLoggingListener - Test "
    "createExternalSystemUnableInteractWithExternalSystem has been broken with exception org.testng.TestException :\n"
    "Incorrect Error Type. Expected :  UNABLE_INTERACT_WITH_EXTERNAL_SYSTEM, but was 'PROJECT_NOT_FOUND'."
)

HISTORY_TEXTS = [
    "new-string [TestNG-tests-SPECIALNUMBER] ERROR c.e.t.r.q.w.c.FailureLoggingListener - Test "
    "createExternalSystemUnableInteractWithExternalSystem has been fail with exception org.testng.TestException :\n"
    "Incorrect Error Type. Expected :  UNABLE_INTERACT_WITH_EXTERNAL_SYSTEM, but was 'PROJECT_NOT_FOUND'.,"
    "new-string [TestNG-tests-SPECIALNUMBER] ERROR c.e.t.r.q.w.c.FailureLoggingListener - Test "
    "createExternalSystemUnableInteractWithExternalSystem has been failed with exception org.testng.TestException :\n"
    "Incorrect Error Type. Expected :  UNABLE_INTERACT_WITH_EXTERNAL_SYSTEM, but was 'PROJECT_NOT_FOUND'.",
    "new-string [TestNG-tests-SPECIALNUMBER] ERROR c.e.t.r.q.w.c.FailureLoggingListener - Test "
    "createExternalSystemUnableInteractWithExternalSystem has been failure with exception org.testng.TestException :\n"
    "Incorrect Error Type. Expected :  UNABLE_INTERACT_WITH_EXTERNAL_SYSTEM, but was 'PROJECT_NOT_FOUND'.",
    "new-string [TestNG-tests-SPECIALNUMBER] ERROR c.e.t.r.q.w.c.FailureLoggingListener - Test "
    "createExternalSystemUnableInteractWithExternalSystem has been break with exception org.testng.TestException :\n"
    "Incorrect Error Type. Expected :  UNABLE_INTERACT_WITH_EXTERNAL_SYSTEM, but was 'PROJECT_NOT_FOUND'.",
    "new-string [TestNG-tests-SPECIALNUMBER] ERROR c.e.t.r.q.w.c.FailureLoggingListener - Test "
    "createExternalSystemUnableInteractWithExternalSystem has been ended with exception org.testng.TestException :\n"
    "Incorrect Error Type. Expected :  UNABLE_INTERACT_WITH_EXTERNAL_SYSTEM, but was 'PROJECT_NOT_FOUND'.",
]


def test_calculate_text_similarity_script_scenarios():
    """Users complain that if they "slightly" change log message analyzer stops to classify test items because of IDF.

    This test ensures that IDF is off for `calculate_text_similarity` function, which is used in classification.
    """
    previous_similarities = None
    for n in range(1, len(HISTORY_TEXTS) + 1):
        result = text_processing.calculate_text_similarity(REQUEST_TEXT, HISTORY_TEXTS[:n])
        assert len(result) == n
        if previous_similarities:
            for i, r in enumerate(previous_similarities):
                assert result[i].similarity == pytest.approx(r.similarity, abs=0.01)
        previous_similarities = result


@pytest.mark.parametrize(
    "test_texts, expected_result",
    [
        (["a", "a", "a"], [2]),
        (["a", "b", "a"], [1, 2]),
        (["a", "b", "b"], [0, 2]),
        (["a", "b", "a", "b"], [2, 3]),
        (["a", "b", "a", "b", "a"], [3, 4]),
        (["a", "b", "a", "b", "a", "c"], [3, 4, 5]),
    ],
)
def test_find_last_unique_texts(test_texts, expected_result):
    logs_left = text_processing.find_last_unique_texts(0.95, test_texts)
    assert logs_left == expected_result


@pytest.mark.parametrize(
    "threshold, test_texts, expected_result",
    [
        (0.95, ["connection refused"], [0]),
        (1.0, ["connection refused"], [0]),
        (0.95, ["connection refused", "connection refused"], [1]),
        # Equal texts are duplicates at any threshold
        (1.0, ["connection refused", "connection refused", "connection refused"], [2]),
        (0.0, ["connection refused", "timeout expired"], [1]),
        (0.95, ["connection refused", "timeout expired"], [0, 1]),
        (0.95, ["connection refused", "timeout expired", "connection refused", "timeout expired"], [2, 3]),
    ],
)
def test_find_last_unique_texts_shortcuts(threshold, test_texts, expected_result):
    assert text_processing.find_last_unique_texts(threshold, test_texts) == expected_result


@pytest.mark.parametrize("test_texts", [[""], ["  "], ["", ""], ["!!!", "!!!"]])
def test_find_last_unique_texts_without_tokens(test_texts):
    with pytest.raises(ValueError):
        text_processing.find_last_unique_texts(0.95, test_texts)


@pytest.mark.parametrize("batch_size", [1, 2, 3, 1000])
def test_find_last_unique_texts_in_batches(monkeypatch, batch_size):
    texts = ["connection refused", "timeout expired", "connection refused", "disk is full", "timeout expired"]
    monkeypatch.setattr(text_processing, "DEDUP_BATCH_SIZE", batch_size)
    assert text_processing.find_last_unique_texts(0.95, texts) == [2, 3, 4]


def test_detecting_messages():
    example_logs = get_fixture("example_logs.json", to_json=True)
    for idx, example in enumerate(example_logs):
        det_message, stacktrace = text_processing.detect_log_description_and_stacktrace(example["log"])
        assert det_message == example["detected_message"], f"Error in the test case number: {idx}"
        assert stacktrace == example["stacktrace"], f"Error in the test case number: {idx}"


def test_calculate_text_similarity_batch_matches_one_call_per_base_text():
    """The batch compares every base text with every other text exactly as separate calls do."""
    base_texts = [
        "java.lang.NullPointerException at com.example.Service.call",
        "",
        "Connection refused to database host",
        "java.lang.NullPointerException at com.example.Service.call",
        "the a an",
    ]
    other_texts = [
        "Connection refused to database server",
        "java.lang.NullPointerException at com.example.Other.call",
        "",
        "the a an",
        "Timeout waiting for element",
    ]

    batch = text_processing.calculate_text_similarity_batch(base_texts, other_texts)

    assert len(batch) == len(base_texts)
    for base_text, row in zip(base_texts, batch):
        assert row == text_processing.calculate_text_similarity(base_text, other_texts)


LONG_TOKEN = "A" * 65537


@pytest.mark.timeout(10)
@pytest.mark.parametrize(
    "text, expected_codes",
    [
        ("response_code: 404", ["404"]),
        ("http_status = 503, expected 200", ["503", "200"]),
        ("error_code:", []),
        ("error_code_name: 500", []),
        ("error_codes: 500", []),
        pytest.param(f"value={LONG_TOKEN}&error_code=500", ["500"], id="long-token-error-code-parameter"),
        pytest.param(f"{LONG_TOKEN}_code: 404", ["404"], id="long-token-code-suffix"),
        pytest.param(f"{LONG_TOKEN}_status: 502", ["502"], id="long-token-status-suffix"),
        pytest.param(f"value={LONG_TOKEN}&page=START, response:", [], id="long-token-without-code"),
    ],
)
def test_get_potential_status_codes_suffix_patterns(text, expected_codes):
    assert text_processing.get_potential_status_codes(text) == expected_codes


@pytest.mark.timeout(10)
@pytest.mark.parametrize(
    "text, expected_exceptions",
    [
        ("java.lang.NullPointerException: null", ["java.lang.NullPointerException"]),
        ("AssertionError and TestFailure", ["AssertionError", "TestFailure"]),
        ("Error: failure, exception", []),
        ("abcerror", ["abcerror"]),
        ("abError", []),
        ("errorCode", []),
        pytest.param(f"value={LONG_TOKEN}", [], id="long-token-without-key-word"),
        pytest.param(f"{LONG_TOKEN}Error", [f"{LONG_TOKEN}Error"], id="long-token-with-key-word"),
    ],
)
def test_get_found_exceptions(text, expected_exceptions):
    assert text_processing.get_found_exceptions(text) == expected_exceptions


VERY_LONG_TOKEN = "A" * (4 * 65537)


@pytest.mark.timeout(10)
@pytest.mark.parametrize(
    "text, expected_text",
    [
        (
            "at com.example.Service$$EnhancerBySpringCGLIB$$1a2b3c.call(<generated>)\nnext",
            "\nnext",
        ),
        pytest.param(
            f"value={VERY_LONG_TOKEN}\n\tat com.example.Service$$EnhancerBySpringCGLIB$$1a2b3c.call(<generated>)"
            "\nnext",
            f"value={VERY_LONG_TOKEN}\nnext",
            id="generated-line-after-long-token",
        ),
        pytest.param(
            f"value={VERY_LONG_TOKEN}&token=1",
            f"value={VERY_LONG_TOKEN}&token=1",
            id="long-token-without-generated-line",
        ),
    ],
)
def test_remove_generated_parts_long_token(text, expected_text):
    assert text_processing.remove_generated_parts(text) == expected_text
