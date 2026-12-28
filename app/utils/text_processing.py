#  Copyright 2023 EPAM Systems
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#  https://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import math
import re
import string
import urllib.parse
from functools import lru_cache
from typing import Iterable, Optional

import nltk
import numpy as np
from nltk.stem import WordNetLemmatizer
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.commons.model.launch_objects import SimilarityResult

STOPWORDS = nltk.corpus.stopwords.words("english")
STOPWORDS_ALL = set(STOPWORDS)
LEMMATIZER = WordNetLemmatizer()
LINE_LENGTH = 100
MIN_LINE_LENGTH = 12
FILE_EXTENSIONS = ["java", "php", "cpp", "cs", "c", "h", "js", "swift", "rb", "py", "scala"]


def create_punctuation_map(split_urls: bool) -> dict[str, str | int | None]:
    translate_map: dict[str, str | int | None] = {}
    for punct in string.punctuation + "<>{}[];=()'\"":
        if punct != "." and (split_urls or punct not in ["/", "\\"]):
            translate_map[punct] = " "
    return translate_map


PUNCTUATION_MAP_NO_SPLIT_URLS = create_punctuation_map(False)
PUNCTUATION_MAP_SPLIT_URLS = create_punctuation_map(True)


def replace_patterns(text: str, patterns: Iterable[tuple[re.Pattern, str]]) -> str:
    """Removes starting patterns from the text."""
    result = text
    for p, repl in patterns:
        result = p.sub(repl, result)
    return result


def remove_patterns(text: str, patterns: Iterable[re.Pattern]) -> str:
    """Removes starting patterns from the text."""
    return replace_patterns(text, [(p, "") for p in patterns])


DELIM: str = r"(?:\s*-\s*)|(?:\s*\|\s*)"

DATETIME_TAG = "SPECIALDATETIME"
TIME_ZONE: str = r"(?:\s?(?:Z|UTC|GMT|[+-]\d{2}:?\d{2}))?"
FULL_TIME: str = rf"\d{{1,2}}:\d{{2}}:\d{{2}}(?:[.,]\d+)?{TIME_ZONE}"
SHORT_TIME: str = rf"\d{{1,2}}:\d{{2}}(?::\d{{2}}(?:[.,]\d+)?)?{TIME_ZONE}"
DATE_SEPARATOR: str = r"[-/.]"
FULL_YEAR_DATE: str = (
    rf"(?:\d{{4}}{DATE_SEPARATOR}\d{{1,2}}{DATE_SEPARATOR}\d{{1,2}}"
    rf"|\d{{1,2}}{DATE_SEPARATOR}\d{{1,2}}{DATE_SEPARATOR}\d{{4}})"
)
SHORT_YEAR_DATE: str = rf"\d{{1,2}}{DATE_SEPARATOR}\d{{1,2}}{DATE_SEPARATOR}\d{{1,2}}"
DATE_TIME_SEPARATOR: str = r"(?:T|[ \t]+)"
# A date with a 4-digit year and an optional time, a date with a 2-digit year and a time with seconds, or a time with
# seconds: a date without a 4-digit year can be a version, a time without seconds can be a ratio or a score
DATETIME_PATTERN = re.compile(
    rf"(?<![\w.:/-])(?:{FULL_YEAR_DATE}(?:{DATE_TIME_SEPARATOR}{SHORT_TIME})?"
    rf"|(?:{SHORT_YEAR_DATE}{DATE_TIME_SEPARATOR})?{FULL_TIME})(?![\w:/-])"
)
# The tag of a date and time which starts a log line, with its brackets and delimiter: a log line prefix goes after it
STARTING_DATETIME: str = rf"(?P<datetime>\[?{DATETIME_TAG}]?(?:{DELIM})?\s*)?"


def replace_datetimes(text: str) -> str:
    """Replace all dates and times in the text with `DATETIME_TAG`.

    Dates and times differ from run to run, so they are replaced with the tag as numbers are, and the texts of the
    same failure stay the same.

    :param text: The text
    :return: The text with the tag instead of dates and times
    """
    return DATETIME_PATTERN.sub(DATETIME_TAG, text)


def starting_pattern(prefix: str) -> re.Pattern:
    """Compile a pattern of a log line prefix, which may go after the starting date and time tag.

    :param prefix: The pattern of the prefix
    :return: The compiled pattern
    """
    return re.compile(rf"^{STARTING_DATETIME}{prefix}")


def remove_starting_patterns(text: str, patterns: Iterable[re.Pattern]) -> str:
    """Remove log line prefixes from the beginning of the text, the starting date and time tag stays.

    :param text: The text with dates and times replaced, see `replace_datetimes`
    :param patterns: The patterns compiled with `starting_pattern`
    :return: The text without the prefixes
    """
    result = text
    for p in patterns:
        result = p.sub(lambda match: f"{DATETIME_TAG} " if match.group("datetime") else "", result)
    return result


LOG_LEVEL: str = r"(?:TRACE|DEBUG|INFO|WARN|ERROR|FATAL)\s?"
LOG_LEVEL_PATTERNS: Iterable[re.Pattern] = [
    starting_pattern(rf"{LOG_LEVEL}(?:{DELIM})?\s+"),
    starting_pattern(rf"\[{LOG_LEVEL}](?:{DELIM})?\s+"),
    starting_pattern(rf"\({LOG_LEVEL}\)(?:{DELIM})?\s+"),
]


def remove_starting_log_level(text: str) -> str:
    """Removes log level at the beginning of the text."""
    return remove_starting_patterns(text, LOG_LEVEL_PATTERNS)


THREAD_ID_PATTERN: str = r"\d+\s+-+\s*"
THREAD_ID_PATTERNS: Iterable[re.Pattern] = [
    starting_pattern(rf"{THREAD_ID_PATTERN}(?:{DELIM})?\s+"),
]


def remove_starting_thread_id(text: str) -> str:
    """Removes thread id at the beginning of the text."""
    return remove_starting_patterns(text, THREAD_ID_PATTERNS)


# A thread name in brackets, which is not the bracketed date and time tag
THREAD_NAME_PATTERN: str = rf"\[(?!{DATETIME_TAG}])[^\]]*]"
THREAD_NAME_PATTERNS: Iterable[re.Pattern] = [starting_pattern(rf"{THREAD_NAME_PATTERN}(?:{DELIM})?\s+")]


def remove_starting_thread_name(text: str) -> str:
    """Removes thread name at the beginning of the text."""
    return remove_starting_patterns(text, THREAD_NAME_PATTERNS)


def filter_empty_lines(log_lines: list[str]) -> list[str]:
    return [line for line in log_lines if line.strip()]


def delete_empty_lines(log: str) -> str:
    """Delete empty lines"""
    return "\n".join(filter_empty_lines(log.split("\n")))


def calculate_line_number(text: str, max_line_length: int = 0, min_line_length: int = MIN_LINE_LENGTH) -> int:
    """Calculate the number of non-empty lines in the text.

    Lines are stripped before counting. A line shorter than `min_line_length` is joined with the next lines until the
    joined line reaches `min_line_length`, so a sequence of short lines counts as one line.

    :param text: The text to count lines in
    :param max_line_length: If greater than zero, a line longer than this is counted as several lines, one per every
                            `max_line_length` characters (or part of it)
    :param min_line_length: The minimal length of a line, shorter lines are joined with the next ones
    :return: The number of lines
    """
    line_number = 0
    joined_length = 0
    for line in text.split("\n"):
        line_length = len(line.strip())
        if not line_length:
            continue
        joined_length += line_length
        if joined_length < min_line_length:
            continue
        line_number += math.ceil(joined_length / max_line_length) if max_line_length > 0 else 1
        joined_length = 0
    if joined_length:
        line_number += 1
    return line_number


def is_python_log(log):
    """Tries to find whether a log was for the Python language"""
    found_file_extensions = list(set(re.findall(r"\.(%s)(?!\.)\b" % "|".join(FILE_EXTENSIONS), log)))
    if len(found_file_extensions) == 1 and found_file_extensions[0] == "py":
        return True
    return False


def is_starting_message_pattern(text):
    processed_text = text
    res = re.search(r"\w*\s*\(\s*.*\.%s:\d+\s*\)" % "|".join(FILE_EXTENSIONS), processed_text)
    if res and processed_text.startswith(res.group(0)):
        return True
    return False


FOUND_EXCEPTION_PATTERNS = [
    re.compile(rf"\S{{3}}{key_word}(?:\s|$)") for key_word in ["error", "exception", "failure"]
]


def get_found_exceptions(text: Optional[str], to_lower: bool = False) -> list[str]:
    """Extract exception and errors from logs"""
    if not text:
        return []
    unique_exceptions = set()
    found_exceptions = []
    for word in split_words(text, to_lower=to_lower):
        for pattern in FOUND_EXCEPTION_PATTERNS:
            if pattern.search(word.lower()) is not None:
                if word not in unique_exceptions:
                    found_exceptions.append(word)
                    unique_exceptions.add(word)
                break
    return found_exceptions


def detect_log_parts_python(message, default_log_number=1):
    detected_message_lines = []
    stacktrace_lines = []
    traceback_begin = False
    detected_message_begin = True
    skip_exceptions_finding = False
    for idx, line in enumerate(message.split("\n")):
        for key_word in ["stacktrace", "stack trace", "stack-trace", "traceback", "trace back"]:
            if key_word in line.lower():
                traceback_begin = True
                detected_message_begin = False
                skip_exceptions_finding = True
                break

        if not skip_exceptions_finding and get_found_exceptions(line):
            detected_message_begin = True
            traceback_begin = False
        if traceback_begin:
            stacktrace_lines.append(line)
        elif detected_message_begin:
            detected_message_lines.append(line)
        skip_exceptions_finding = False
    if len(detected_message_lines) == 0:
        detected_message_lines = stacktrace_lines[-default_log_number:]
        stacktrace_lines = stacktrace_lines[:-default_log_number]
    return "\n".join(detected_message_lines), "\n".join(stacktrace_lines)


def is_line_from_stacktrace(text: str) -> bool:
    """Detects if the line is a stacktrace part"""
    if is_starting_message_pattern(text):
        return False

    res = re.sub(r"(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}):(\d+)", "", text)
    res = re.sub(r"(?<=:)\d+(?=\)?]?(\n|$))", " ", res)
    if res != text:
        return True
    res = re.sub(r"line\s*\d+\s*(?:(?=, in)|(?=,in)|(?=\n)|(?=$))", "line ", res, flags=re.I)
    if res != text:
        # C# stacktrace line
        return True
    res = re.sub("|".join([r"\.%s(?!\.)\b" % ext for ext in FILE_EXTENSIONS]), " ", res, flags=re.I)
    if res != text:
        return True
    result = re.search(r"^\s*at\s[^(]*\([^)]*\)\s*$", res)
    if result and result.group(0) == res:
        # Java stacktrace line
        return True
    else:
        result = re.search(r"^\s*\w+([./]\s*\w+)+\s*\(.*?\)\s*$", res)
        if result and result.group(0) == res:
            return True
    return False


def detect_log_description_and_stacktrace(message: str) -> tuple[str, str]:
    """Split a log into a log message and stacktrace"""
    if calculate_line_number(message, min_line_length=0) > 2:
        if is_python_log(message):
            return detect_log_parts_python(message)
        split_lines = message.split("\n")
        detected_message_lines = []
        stacktrace_lines = []
        for idx, line in enumerate(split_lines):
            if is_line_from_stacktrace(line):
                stacktrace_lines.append(line)
            else:
                detected_message_lines.append(line)

        if not detected_message_lines:
            detected_message_lines = stacktrace_lines[:1]
            stacktrace_lines = stacktrace_lines[1:]

        return "\n".join(detected_message_lines), "\n".join(stacktrace_lines)
    return message, ""


SQR_BRCKTS = r"\[[^]]*]"
RND_BRCKTS = r"\([^)]*\)"
CRL_BRCKTS = r"\{[^}]*}"
BRCKTS_TXT = re.compile(rf"{SQR_BRCKTS}|{RND_BRCKTS}|{CRL_BRCKTS}")


def clean_from_brackets(text: str) -> str:
    """Removes all brackets and text inside them from the given text."""
    return BRCKTS_TXT.sub("", text)


SPECIAL_CHARACTER_PATTERN = re.compile(r'[/?&=#@:.*!$%^+~\\|,;<>\[\]{}()`"\'_]')


def clean_special_chars(text: str) -> str:
    """Removes all special characters in the given text."""
    return SPECIAL_CHARACTER_PATTERN.sub(" ", text)


# Mute Sonar's "Group parts of the regex together to make the intended operator precedence explicit." which is invalid
HTTP_CODE = r"[1-5]\d{2}"
STATUS_CODES_PATTERNS = [
    re.compile(
        r"\bcode[^\w.]+({0})\D*({0})?|\bcode[^\w.]+({0})?$".format(HTTP_CODE),
        flags=re.IGNORECASE,
    ),
    re.compile(r"\w_code[^\w.]+({0})\D*({0})?|\w_code[^\w.]+({0})?$".format(HTTP_CODE), flags=re.IGNORECASE),
    re.compile(r"\bstatus[^\w.]+({0})\D*({0})?|\bstatus[^\w.]+({0})?$".format(HTTP_CODE), flags=re.IGNORECASE),
    re.compile(r"\w_status[^\w.]+({0})\D*({0})?|\w_status[^\w.]+({0})?$".format(HTTP_CODE), flags=re.IGNORECASE),
    re.compile(
        r"\bcode\W+expected[:.\s-]+[\"'`]?({0})\D*({0})?|\bcode\W+expected[:.\s-]+[\"'`]?({0})[\"'`]?$".format(
            HTTP_CODE
        ),
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\"(?:statusCode|status_code|httpCode|http_code|responseCode|response_code)\":\s*\"?({0})\b".format(
            HTTP_CODE
        ),
        flags=re.IGNORECASE,
    ),
]


def _get_matched_codes(match: re.Match[str]) -> list[str]:
    """Get non-empty status codes captured by a status code pattern match.

    :param match: The match of one of the status code patterns.
    :return: Stripped captured codes, without empty ones.
    """
    codes = (code.strip() for code in match.groups() if code)
    return [code for code in codes if code]


def get_potential_status_codes(text: str) -> list[str]:
    potential_codes_list = []
    for line in text.split("\n"):
        for pattern in STATUS_CODES_PATTERNS:
            result = pattern.search(line)
            if result:
                potential_codes_list.extend(_get_matched_codes(result))
    return potential_codes_list


def get_unique_strings(strings: list[str]) -> list[str]:
    """Get unique strings from the list.

    :param strings: List of strings to filter.
    :return: List of unique strings.
    """
    if not strings:
        return []
    unique_strings = set()
    result = []
    for code in strings:
        if code not in unique_strings:
            unique_strings.add(code)
            result.append(code)
    return result


def get_unique_potential_status_codes(text: str) -> list[str]:
    """Get unique potential status codes from the text."""
    return get_unique_strings(get_potential_status_codes(text))


NUMBER_PATTERN = re.compile(r"\b\d+\b")
NUMBER_PART_PATTERN = re.compile(r"\d+")
NUMBER_TAG = "SPECIALNUMBER"


def remove_numbers(text: str) -> str:
    """Sanitize text by deleting all numbers"""
    result = NUMBER_PATTERN.sub(NUMBER_TAG, text)
    result = NUMBER_PART_PATTERN.sub("", result)
    return result


def first_lines(log_str: str, n_lines: int) -> str:
    """Take n first lines."""
    return "\n".join((log_str.split("\n")[:n_lines])) if n_lines >= 0 else log_str


def prepare_message_for_clustering(
    message: Optional[str], number_of_log_lines: int, clean_numbers: bool, leave_log_structure: bool = False
) -> Optional[str]:
    if not message:
        return None
    potential_status_codes = get_unique_potential_status_codes(message)
    message = replace_datetimes(message)
    if clean_numbers:
        status_codes_replaced = {}
        for idx, code in enumerate(potential_status_codes):
            replaced_code = "#&#" * (idx + 1)
            status_codes_replaced[replaced_code] = code
            message = re.sub(rf"\b{code}\b", replaced_code, message)
        message = remove_numbers(message)
        for code_replaced in sorted(status_codes_replaced.keys(), reverse=True):
            message = re.sub(code_replaced, str(status_codes_replaced[code_replaced]), message)
    message = delete_empty_lines(message)
    message = first_lines(message, number_of_log_lines)
    if leave_log_structure:
        return message
    words = split_words(message, min_word_length=2, only_unique=False, to_lower=False)
    if len(words) == 1:
        return " ".join(words) + " error"
    return " ".join(words)


REGEX_STYLE_TAG = re.compile(r'<style(?:\s+\S+\s*=\s*"[^"]*")*\s*>[^<]*</style>')
REGEX_SCRIPT_TAG = re.compile(r'<script(?:\s+\S+\s*=\s*"[^"]*")*\s*>[^<]*</script>')
REGEX_HTML_TAGS = re.compile(
    r'</?\w+(?:\s+[^>\s]+\s*=\s*"[^"]*"\s?|\s+[^>\s]+\s*)*>'
    r"|&([a-zA-Z0-9]+"
    r"|#[0-9]{1,6}"
    r"|#x[0-9a-fA-F]{1,6});"
)


def clean_text_from_html_tags(message: str) -> str:
    """Removes style and script tags together with inner text and removes html tags"""
    message = re.sub(REGEX_STYLE_TAG, " ", message)
    message = re.sub(REGEX_SCRIPT_TAG, " ", message)
    message = re.sub(REGEX_HTML_TAGS, " ", message)
    return message


def clean_html(message):
    """Removes html tags inside the parts with <.*?html.*?>...</html>"""
    all_lines = []
    started_html = False
    finished_with_html_tag = False
    html_part = []
    for idx, line in enumerate(message.split("\n")):
        if re.search(r'<html(?:\s+\S+\s*=\s*"[^"]*")*\s*>', line):
            started_html = True
            html_part.append(line)
        else:
            if started_html:
                html_part.append(line)
            else:
                all_lines.append(line)
        if "</html>" in line:
            finished_with_html_tag = True
        if finished_with_html_tag:
            all_lines.append(clean_text_from_html_tags("\n".join(html_part)))
            html_part = []
            finished_with_html_tag = False
            started_html = False
    if len(html_part) > 0:
        all_lines.extend(html_part)
    return delete_empty_lines("\n".join(all_lines))


def split_text_on_words(text: str, min_word_length: int, only_unique: bool) -> list[str]:
    all_unique_words = set()
    all_words = []
    for w in text.split():
        w = w.strip().strip(".")
        if w != "" and len(w) >= min_word_length:
            if w in STOPWORDS_ALL:
                continue
            if only_unique:
                if w in all_unique_words:
                    continue
                all_unique_words.add(w)
            all_words.append(w)
    return all_words


def split_words(
    text: str, min_word_length: int = 0, only_unique: bool = True, split_urls: bool = True, to_lower: bool = True
) -> list[str]:
    if not text:
        return []

    if split_urls:
        result = text.translate(str.maketrans(PUNCTUATION_MAP_SPLIT_URLS))
    else:
        result = text.translate(str.maketrans(PUNCTUATION_MAP_NO_SPLIT_URLS))
    result = result.strip().strip(".").strip()
    if to_lower:
        result = result.lower()

    return split_text_on_words(result, min_word_length, only_unique)


def find_only_numbers(detected_message_with_numbers: str) -> str:
    """Removes all non digit symbols and concatenates unique numbers"""
    detected_message_only_numbers = re.sub(r"[^\d ._]", "", detected_message_with_numbers)
    return " ".join(split_words(detected_message_only_numbers, only_unique=False))


def enrich_text_with_method_and_classes(text: str) -> str:
    new_lines = []
    for line in text.split("\n"):
        new_line = line
        found_values = []
        for w in split_words(line, split_urls=True, to_lower=False):
            if len(w.split(".")) > 2:
                last_word = w.split(".")[-1]
                if len(last_word) > 3:
                    found_values.append(w)
        for val in sorted(found_values, key=lambda x: len(x.split(".")), reverse=False):
            words = val.split(".")
            full_path = val
            for i in [2, 1]:
                full_path = full_path + " " + ".".join(words[-i:])
            full_path = full_path + " "
            new_line = re.sub(rf"\b(?<!\.){val}(?!\.)\b", full_path, new_line)
        new_lines.append(new_line)
    return "\n".join(new_lines)


SPLIT_WORDS_PATTERN = "([A-Z][^A-Z]+)"


def preprocess_test_item_name(text: str) -> str:
    result = text.replace("-", " ").replace("_", " ")
    all_words = []
    words = split_words(result, to_lower=False, only_unique=False)
    for w in words:
        if "." not in w:
            all_words.extend([s.strip() for s in re.split(SPLIT_WORDS_PATTERN, w) if s.strip()])
        else:
            all_words.extend([s.strip() for s in enrich_text_with_method_and_classes(w).split(" ") if s.strip()])
            all_words.extend([s.strip() for s in re.split(SPLIT_WORDS_PATTERN, w.split(".")[-1]) if s.strip()])
    return " ".join(all_words)


def find_test_methods_in_text(text: str) -> list[str]:
    """Find test class and method references in the text.

    Results keep the order they were found in and are de-duplicated, so the same text always
    produces the same sequence. Callers join this into the indexed `found_tests_and_methods`
    field and feed it to `replace_text_pieces`, both of which would otherwise vary between
    processes with string hash randomization.

    :param text: Text to search for test and method references
    :return: Unique test and method references, in the order they appear
    """
    test_methods = []
    residual = text
    while True:
        match = re.search(r"\b[^\s()/\\:]+(?:Test|Step)s?\.", residual)
        if not match:
            break
        match_str = residual[match.start() : match.end()]
        residual = residual[match.end() :]
        match = re.search(r"^[^\s()/\\:]+", residual)
        if match:
            match_str += residual[match.start() : match.end()]
            residual = residual[match.end() :]
        test_methods.append(match_str)

    for m in re.findall(r"\b[^\s()/\\:]+\.(?:spec|cy)\.[jt]s\b", text):
        if m.strip():
            test_methods.append(m.strip())

    final_test_methods = []
    seen: set[str] = set()
    for method in test_methods:
        if method in seen or get_found_exceptions(method):
            continue
        seen.add(method)
        final_test_methods.append(method)
    return final_test_methods


def preprocess_found_test_methods(text: str) -> str:
    all_words = []
    words = split_words(text, to_lower=False, only_unique=False)
    for w in words:
        if "." not in w:
            all_words.extend([s.strip() for s in re.split(SPLIT_WORDS_PATTERN, w) if s.strip()])
        else:
            all_words.append(w)
    return " ".join(all_words)


def preprocess_words(text):
    all_words = []
    for w in re.finditer(r"[\w.]+", text):
        word_normalized = re.sub(r"^\w\.", "", w.group(0))
        word = word_normalized.replace("_", "")
        if len(word) >= 3:
            all_words.append(word.lower())
        split_parts = word_normalized.split("_")
        split_words_list = []
        if len(split_parts) > 2:
            for idx in range(len(split_parts)):
                if idx != len(split_parts) - 1:
                    split_words_list.append("".join(split_parts[idx : idx + 2]).lower())
            all_words.extend(split_words_list)
        if "." not in word_normalized:
            split_words_list = []
            split_parts = [s.strip() for s in re.split(SPLIT_WORDS_PATTERN, word) if s.strip()]
            if len(split_parts) > 2:
                for idx in range(len(split_parts)):
                    if idx != len(split_parts) - 1:
                        if len("".join(split_parts[idx : idx + 2]).lower()) > 3:
                            split_words_list.append("".join(split_parts[idx : idx + 2]).lower())
            all_words.extend(split_words_list)
    return all_words


UUID = r"[0-9a-fA-F]{8}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{12}"
TRUNCATED_UUID = r"[0-9a-fA-F]{16,48}|[0-9a-fA-F]{10,48}\.\.\."
NAMED_UUID = r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-(\w+)"
UUID_TAG = "SPECIALUUID"
GUID_UUID_PATTERNS: Iterable[tuple[re.Pattern, str]] = [
    (re.compile(rf"\b{UUID}\b"), UUID_TAG),
    (re.compile(rf"\b{TRUNCATED_UUID}\b"), UUID_TAG),
    (re.compile(rf"\b{NAMED_UUID}\b"), rf"{UUID_TAG} \1"),
]


def remove_guid_uuids_from_text(text: str) -> str:
    return replace_patterns(text, GUID_UUID_PATTERNS)


HEX_TAG = "SPECIALHEX"
HEX = r"0x[0-9a-fA-F]{6,}"
HEX_PATTERNS: Iterable[tuple[re.Pattern, str]] = [
    (re.compile(rf"\b{HEX}\b"), HEX_TAG),
]


def remove_hex_from_text(text: str) -> str:
    return replace_patterns(text, HEX_PATTERNS)


def replace_tabs_for_newlines(message: str) -> str:
    return message.replace("\t", "\n")


HORIZONTAL_WHITESPACE = (
    r" \t\u00A0\u1680\u180E\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200A\u202F\u205F\u3000"
)
LINE_ENDING_PATTERN = re.compile(rf"[{HORIZONTAL_WHITESPACE}]*\r?\n")


def unify_line_endings(message: str) -> str:
    return LINE_ENDING_PATTERN.sub(r"\n", message)


SPACE_PATTERN = re.compile(rf"[{HORIZONTAL_WHITESPACE}]+")
NEWLINE_SPACE_PATTERN = re.compile(rf"[{HORIZONTAL_WHITESPACE}]*\n[{HORIZONTAL_WHITESPACE}]*")
SPACE_REPLACEMENT = " "
NEWLINE_SPACE_REPLACEMENT = "\n"
SPACE_PATTERNS: Iterable[tuple[re.Pattern, str]] = [
    (SPACE_PATTERN, SPACE_REPLACEMENT),
    (NEWLINE_SPACE_PATTERN, NEWLINE_SPACE_REPLACEMENT),
]


def unify_spaces(message: str) -> str:
    return replace_patterns(message, SPACE_PATTERNS)


def fix_big_encoded_urls(message):
    """Decodes urls encoded with %12, etc. and removes brackets to separate url"""
    new_message = message
    try:
        new_message = urllib.parse.unquote(message)
    except:  # noqa
        pass
    if new_message != message:
        return re.sub(r"[(){}#%]", " ", new_message)
    return message


INNER_CLASS_EXTERNAL_PATTERN = re.compile(r"\b((?:[a-zA-Z0-9_-]+/|\\)+)([a-zA-Z0-9_-]+)\$([a-zA-Z0-9_-]+\.class)\b")
INNER_CLASS_INTERNAL_PATTERN = re.compile(r"(?<=[.$])([a-zA-Z0-9_-]+)\$(?=[a-zA-Z0-9_-]+[.$(@])")
GENERATED_LINE_PATTERN = re.compile(
    (
        r"\s*(?:at\s*)?(?<![a-zA-Z0-9_-])(?:[a-zA-Z0-9_-]+\.)+(?:[a-zA-Z0-9_-]+\$\$)+[0-9a-f]+\."
        r"(?:[a-zA-Z0-9_-]+\$|\.)*[a-zA-Z0-9_-]+\(<generated>\).*"
    )
)
CLASS_NAME_WITH_MEMORY_REFERENCE_PATTERN = re.compile(r"\b((?:[a-zA-Z0-9_-]+\.)+)([a-zA-Z0-9_-]+)@[0-9a-f]+\b")
TRUNCATED_STACKTRACE_PATTERN = re.compile(r"\s*\.\.\. \d+ more.*")
STACKTRACE_PATTERNS: Iterable[tuple[re.Pattern, str]] = [
    (GENERATED_LINE_PATTERN, r""),
    (INNER_CLASS_EXTERNAL_PATTERN, r"\1\2.\3"),
    (INNER_CLASS_INTERNAL_PATTERN, r"\1."),
    (CLASS_NAME_WITH_MEMORY_REFERENCE_PATTERN, r"\1\2"),
    (TRUNCATED_STACKTRACE_PATTERN, r""),
]


def remove_generated_parts(message):
    """Removes lines with '<generated>' keyword and removes parts, like $ab24b, @c321e from words"""
    return replace_patterns(message, STACKTRACE_PATTERNS)


def leave_only_unique_lines(message):
    all_unique = set()
    all_lines = []
    for idx, line in enumerate(message.split("\n")):
        # To remove lines with 'For documentation on this error please visit ...url'
        if "documentation" in line.lower() and "error" in line.lower() and "visit" in line.lower():
            continue
        if line.strip() not in all_unique:
            all_unique.add(line.strip())
            all_lines.append(line)
    return "\n".join(all_lines)


def clean_colon_stacking(text: str) -> str:
    return text.replace(":", " : ")


def clean_from_params(text: str) -> str:
    return clean_special_chars(text)


URL_PATTERN = re.compile(r"\b[\w+]+:/\S+\b", re.IGNORECASE)


def extract_urls(text: str) -> list[str]:
    """Extracts URLs from the given text.

    :param text: The input text from which to extract URLs.
    :return: A list of extracted URLs.
    """
    all_urls = []
    for param in URL_PATTERN.findall(text):
        url = param.strip()
        all_urls.append(url)
    return all_urls


def extract_message_params(text: str) -> list[str]:
    all_unique = set()
    all_params = []
    for param in re.findall(r"(^|\W)('.*'|\".*\")(\W|$)", text):
        param = re.search(r"[^\'\"]+", param[1].strip())
        if param is not None:
            param = param.group(0).strip()
            if param not in all_unique:
                all_unique.add(param)
                all_params.append(param)
    return all_params


def build_url(main_url: str, url_params: list) -> str:
    """Build url by concatenating url and url_params"""
    return main_url + "/" + "/".join(url_params)


def transform_string_feature_range_into_list(text: str) -> list[int]:
    """Converts features from string to list of ids"""
    values = []
    for part in text.split(","):
        if part.strip() == "":
            continue
        if "-" in part:
            start, end = part.split("-")[:2]
            values.extend(list(range(int(start), int(end) + 1)))
        else:
            values.append(int(part))
    return values


def replace_text_pieces(text: str, text_pieces: Iterable[str]) -> str:
    result = text
    for w in sorted(text_pieces, key=lambda x: len(x), reverse=True):
        result = result.replace(w, " ")
    return result


def prepare_es_min_should_match(min_should_match: float) -> str:
    return str(int(min_should_match * 100)) + "%"


ACCESS_OR_REFRESH_TOKEN_PATTERN = r"(?:access|refresh|biometric|jwt)_?token"
JSON_ACCESS_TOKEN = rf'("{ACCESS_OR_REFRESH_TOKEN_PATTERN}"\s*:\s*")[^"]+'
HTTP_ACCESS_TOKEN = (
    r"(Authorization\s*:\s*(?:Bearer|Basic|Digest|HOBA|Mutual|Negotiate|NTLM|VAPID|SCRAM|AWS4-HMAC-SHA256)) .*"
)
TOKEN_TAG = "SPECIALTOKEN"
TOKEN_REPLACEMENT = rf"\1{TOKEN_TAG}"
ACCESS_TOKEN_PATTERNS: Iterable[tuple[re.Pattern, str]] = [
    (re.compile(JSON_ACCESS_TOKEN, re.RegexFlag.IGNORECASE), TOKEN_REPLACEMENT),
    (re.compile(HTTP_ACCESS_TOKEN, re.RegexFlag.IGNORECASE), TOKEN_REPLACEMENT),
]


def remove_access_tokens(text: str) -> str:
    return replace_patterns(text, ACCESS_TOKEN_PATTERNS)


MARKDOWN_MODE_PATTERN = re.compile(r"!!!MARKDOWN_MODE!!!\s*")
MARKDOWN_MODE_REPLACEMENT = ""
MARKDOWN_MODE_PATTERNS: Iterable[tuple[re.Pattern, str]] = [(MARKDOWN_MODE_PATTERN, MARKDOWN_MODE_REPLACEMENT)]


def remove_markdown_mode(text: str) -> str:
    return replace_patterns(text, MARKDOWN_MODE_PATTERNS)


MARKDOWN_CODE_SEPARATOR: str = r"`{3}"
FANCY_TEXT_SEPARATOR_START: str = r"-{3,}=+"
FANCY_TEXT_SEPARATOR_END: str = r"={3,}-+"
MARKDOWN_TEXT_SEPARATOR: str = r"-{3,}"
EQUALITY_TEXT_SEPARATOR: str = r"={3,}"
UNDERSCORE_TEXT_SEPARATOR: str = r"_{3,}"
TEXT_SEPARATORS_PATTERN: str = (
    rf"(?:{FANCY_TEXT_SEPARATOR_START}|{FANCY_TEXT_SEPARATOR_END}"
    rf"|{MARKDOWN_CODE_SEPARATOR}|{MARKDOWN_TEXT_SEPARATOR}|{EQUALITY_TEXT_SEPARATOR}"
    rf"|{UNDERSCORE_TEXT_SEPARATOR})"
)
CODE_SEPARATOR_REPLACEMENT: str = "TEXTDELIMITER"
CODE_SEPARATOR_PATTERNS: Iterable[tuple[re.Pattern, str]] = [
    (re.compile(rf"\n{TEXT_SEPARATORS_PATTERN}\n"), rf" {CODE_SEPARATOR_REPLACEMENT}\n"),
    (re.compile(rf"^{TEXT_SEPARATORS_PATTERN}\n"), rf" {CODE_SEPARATOR_REPLACEMENT}\n"),
    (re.compile(rf"\s*{TEXT_SEPARATORS_PATTERN}\n"), rf" {CODE_SEPARATOR_REPLACEMENT}\n"),
    (re.compile(rf"\n{TEXT_SEPARATORS_PATTERN}\s+"), rf"\n{CODE_SEPARATOR_REPLACEMENT} "),
    (re.compile(rf"\s+{TEXT_SEPARATORS_PATTERN}\s+"), rf" {CODE_SEPARATOR_REPLACEMENT} "),
    (re.compile(rf"^{TEXT_SEPARATORS_PATTERN}\s*"), rf"{CODE_SEPARATOR_REPLACEMENT} "),
    (re.compile(rf"\s+{TEXT_SEPARATORS_PATTERN}$"), rf" {CODE_SEPARATOR_REPLACEMENT}"),
    (re.compile(rf"{TEXT_SEPARATORS_PATTERN}$"), rf" {CODE_SEPARATOR_REPLACEMENT}"),
]


def replace_code_separators(text: str) -> str:
    return replace_patterns(text, CODE_SEPARATOR_PATTERNS)


WEBDRIVER_SCREENSHOT_PATTERN = re.compile(r"(?:\s*-*>\s*)?Webdriver screenshot captured: [^/\0\n.]+\.\w+")
WEBDRIVER_SCREENSHOT_REFERENCE_PATTERN = re.compile(r"\s*Screenshot: file:/(?:[^/\0\n]+/)*[^/\0\n]+")
WEBDRIVER_PAGE_SOURCE_REFERENCE_PATTERN = re.compile(r"\s*Page source: file:/(?:[^/\0\n]+/)*[^/\0\n]+")
WEBDRIVER_BUILD_INFO_PATTERN = re.compile(r"\s*Build info: version: '[^']+', revision: '[^']+'")
WEBDRIVER_DRIVER_INFO_PATTERN = re.compile(r"\s*Driver info: [\w.]+")
WEBDRIVER_SYSTEM_INFO_PATTERN = re.compile(r"\s*System info: (?:[\w.]+: '[^']+', )+[\w.]+: '[^']+'")
WEBDRIVER_DRIVER_CAPABILITIES_PATTERN = re.compile(r"\s*Capabilities {\w+: [^\n]+")

WEBDRIVER_AUXILIARY_INFO_REPLACEMENT = ""
WEBDRIVER_AUXILIARY_PATTERNS: Iterable[tuple[re.Pattern, str]] = [
    (WEBDRIVER_SCREENSHOT_PATTERN, WEBDRIVER_AUXILIARY_INFO_REPLACEMENT),
    (WEBDRIVER_SCREENSHOT_REFERENCE_PATTERN, WEBDRIVER_AUXILIARY_INFO_REPLACEMENT),
    (WEBDRIVER_PAGE_SOURCE_REFERENCE_PATTERN, WEBDRIVER_AUXILIARY_INFO_REPLACEMENT),
    (WEBDRIVER_BUILD_INFO_PATTERN, WEBDRIVER_AUXILIARY_INFO_REPLACEMENT),
    (WEBDRIVER_DRIVER_INFO_PATTERN, WEBDRIVER_AUXILIARY_INFO_REPLACEMENT),
    (WEBDRIVER_SYSTEM_INFO_PATTERN, WEBDRIVER_AUXILIARY_INFO_REPLACEMENT),
    (WEBDRIVER_DRIVER_CAPABILITIES_PATTERN, WEBDRIVER_AUXILIARY_INFO_REPLACEMENT),
]


def remove_webdriver_auxiliary_info(text: str) -> str:
    return replace_patterns(text, WEBDRIVER_AUXILIARY_PATTERNS)


READABLE_NUMBER = "[EXCLUDED NUMBER]"
READABLE_UUID = "[EXCLUDED UUID]"
READABLE_HEX = "[EXCLUDED HEX]"
READABLE_TOKEN = "[EXCLUDED TOKEN]"
READABLE_DATETIME = "[EXCLUDED DATETIME]"


def replace_tokens_with_readable_text(text: str) -> str:
    updated_text = text.replace(NUMBER_TAG, READABLE_NUMBER)
    updated_text = updated_text.replace(UUID_TAG, READABLE_UUID)
    updated_text = updated_text.replace(HEX_TAG, READABLE_HEX)
    updated_text = updated_text.replace(TOKEN_TAG, READABLE_TOKEN)
    updated_text = updated_text.replace(DATETIME_TAG, READABLE_DATETIME)
    return updated_text


SPECIAL_CHARACTERS_PATTERN = re.compile(r"[.:/\\{}()\[\]\"',\-+=!@#$%^&*<>?|~`;_]")
CAMEL_CASE_PATTERN = re.compile(r"([a-z])([A-Z])")
UPPER_LOWER_CASE_PATTERN = re.compile(r"([A-Z])([A-Z][a-z])")


def preprocess_text_for_similarity(text: str) -> list[str]:
    """
    Preprocess text for similarity calculation following the specified requirements.

    :param text: Input text to preprocess
    :return: Preprocessed text ready for similarity calculation
    """
    if not text:
        return []

    result = text

    # 1. Text delimited with dots, slashes, colons, braces, quotes, commas, etc. -> separate words
    result = SPECIAL_CHARACTERS_PATTERN.sub(" ", result)

    # 2. Handle CamelCase and camelCase - insert space before uppercase letters that follow lowercase
    result = CAMEL_CASE_PATTERN.sub(r"\1 \2", result)

    # 3. Handle sequences of uppercase letters followed by lowercase (like XMLHttpRequest -> XML Http Request)
    result = UPPER_LOWER_CASE_PATTERN.sub(r"\1 \2", result)

    # 4. Lowercase everything
    result = result.lower()

    # 5. Replace excessive spaces with one space
    result = re.sub(r"\s+", " ", result).strip()

    # 6. Remove English stopwords and lemmatize, memoizing per distinct word: log vocabularies
    # repeat heavily, and WordNet lookups dominate the cost of this function.
    return [_lemmatize_cached(word) for word in result.split() if word and word not in STOPWORDS_ALL]


@lru_cache(maxsize=200_000)
def _lemmatize_cached(word: str) -> str:
    return LEMMATIZER.lemmatize(word)


@lru_cache(maxsize=4096)
def preprocess_text_for_similarity_joined(text: str) -> str:
    """Preprocess text for similarity comparison and join it into a single string.

    Memoized: similarity comparison repeatedly preprocesses the same request texts, once per
    candidate hit, and the result is a pure function of the input.

    :param text: Input text to preprocess
    :return: Space-joined preprocessed text
    """
    return " ".join(preprocess_text_for_similarity(text))


def _calculate_tfidf_matrix(all_texts: list[str], *, use_idf: bool = False) -> csr_matrix:
    # Use TF-IDF vectorization and cosine similarity for efficient computation
    vectorizer = TfidfVectorizer(
        lowercase=False,  # Already lowercased in preprocessing
        token_pattern=r"\b\w+\b",  # Simple word tokenization
        min_df=1,  # Include all terms
        max_df=1.0,  # Include all terms
        ngram_range=(1, 2),  # Use unigrams and bigrams
        use_idf=use_idf,
    )

    # Fit and transform all texts at once
    tf_matrix: csr_matrix = vectorizer.fit_transform(all_texts)
    return tf_matrix


class _BaseSimilarityMatrix:
    """Cosine similarity of distinct non-empty preprocessed base texts against all distinct non-empty texts."""

    _matrix: Optional[np.ndarray]
    _base_rows: dict[str, int]
    _columns: dict[str, int]

    def __init__(self, processed_bases: list[str], processed_others: list[str]) -> None:
        """Calculate the similarity matrix.

        :param processed_bases: Preprocessed texts to compare from
        :param processed_others: Preprocessed texts to compare against
        """
        # Only rows that need a real cosine computation go into the matrix.
        self._columns = {}
        for processed in processed_bases + processed_others:
            if processed.strip() and processed not in self._columns:
                self._columns[processed] = len(self._columns)

        # Only base texts are compared, so the matrix has a row per distinct base text, not per every text: comparing
        # other texts with each other would grow with the square of their number.
        self._base_rows = {}
        for processed in processed_bases:
            if processed in self._columns and processed not in self._base_rows:
                self._base_rows[processed] = len(self._base_rows)

        self._matrix = None
        if self._columns and self._base_rows:
            tf_matrix = _calculate_tfidf_matrix(list(self._columns))
            base_matrix = tf_matrix[[self._columns[processed] for processed in self._base_rows]]
            self._matrix = cosine_similarity(base_matrix, tf_matrix)

    def get_similarity(self, processed_base: str, processed_other: str) -> float:
        """Get cosine similarity of two non-empty preprocessed texts.

        :param processed_base: Preprocessed base text to compare from
        :param processed_other: Preprocessed text to compare against
        :return: The cosine similarity
        """
        assert self._matrix is not None
        return float(self._matrix[self._base_rows[processed_base], self._columns[processed_other]])


def _get_trivial_similarity(
    base_text: str, other_text: str, processed_base: str, processed_other: str, base_valid: bool, other_valid: bool
) -> Optional[SimilarityResult]:
    """Get similarity of two texts if it does not need the similarity matrix.

    :param base_text: Text to compare from
    :param other_text: Text to compare against
    :param processed_base: Preprocessed text to compare from
    :param processed_other: Preprocessed text to compare against
    :param base_valid: Whether the preprocessed text to compare from is not empty
    :param other_valid: Whether the preprocessed text to compare against is not empty
    :return: The similarity, or None if it should be read from the similarity matrix
    """
    if not base_valid and not other_valid:
        both_empty = not base_text.strip() and not other_text.strip()
        return SimilarityResult(
            similarity=0.0 if both_empty else float(base_text == other_text), both_empty=both_empty
        )
    if not base_valid or not other_valid:
        return SimilarityResult(similarity=0.0, both_empty=False)
    if processed_base == processed_other:
        return SimilarityResult(similarity=1.0, both_empty=False)
    return None


def calculate_text_similarity_batch(base_texts: list[str], other_texts: list[str]) -> list[list[SimilarityResult]]:
    """Calculate similarity of every base text against every other text, in one pass.

    A single term-frequency matrix is fitted for all texts rather than one per base text. That is
    sound because `_calculate_tfidf_matrix` is used with ``use_idf=False``: each row is an
    L2-normalized term-count vector, so the cosine similarity of two rows does not depend on
    which other documents were in the fit - vocabulary contributed by other documents is zero in
    both rows of the pair.

    :param base_texts: Texts to compare from
    :param other_texts: Texts to compare against
    :return: One list of results per base text, each aligned with `other_texts`
    """
    if not base_texts or not other_texts:
        return [[] for _ in base_texts]

    processed_bases = [preprocess_text_for_similarity_joined(text) for text in base_texts]
    processed_others = [preprocess_text_for_similarity_joined(text) for text in other_texts]
    others_valid = [bool(processed.strip()) for processed in processed_others]
    similarity_matrix = _BaseSimilarityMatrix(processed_bases, processed_others)

    all_results: list[list[SimilarityResult]] = []
    for base_text, processed_base in zip(base_texts, processed_bases):
        base_valid = bool(processed_base.strip())
        row: list[SimilarityResult] = []
        for other_text, processed_other, other_valid in zip(other_texts, processed_others, others_valid):
            result = _get_trivial_similarity(
                base_text, other_text, processed_base, processed_other, base_valid, other_valid
            )
            if result is None:
                similarity = similarity_matrix.get_similarity(processed_base, processed_other)
                result = SimilarityResult(similarity=similarity, both_empty=False)
            row.append(result)
        all_results.append(row)
    return all_results


def calculate_text_similarity(base_text: Optional[str], other_texts: list[str]) -> list[SimilarityResult]:
    """
    Calculate similarity between a base text and multiple other texts using TF-IDF vectorization and cosine similarity.

    This function preprocesses all texts according to specified requirements and then
    computes their similarity using computationally efficient methods.

    :param base_text:   Base text to compare against
    :param other_texts: Variable number of texts to compare with the base text

    :return: List of SimilarityResult objects where `similarity` is in [0.0, 1.0]
             and `both_empty` indicates both texts were empty
    """
    if base_text is None or not other_texts:
        return []
    return calculate_text_similarity_batch([base_text], other_texts)[0]


DEDUP_TOKEN = re.compile(r"\b\w+\b")
"""The token pattern of the vectorizer: a text without a token cannot be vectorized."""

DEDUP_BATCH_SIZE = 1000
"""Number of texts compared with all the others at once: a batch takes `8 * DEDUP_BATCH_SIZE * len(texts)` bytes."""


def has_tokens(text: str) -> bool:
    """Check whether the text has at least one word or number, so that it can be compared with other texts.

    :param text: Text to check
    :return: True if the text has a word or a number, False if it is empty or consists of other characters only
    """
    return DEDUP_TOKEN.search(text) is not None


def find_last_unique_texts(threshold: float, texts: list[str]) -> list[int]:
    """Find the last occurrence indices of unique texts using similarity-based deduplication.

    This function identifies duplicate or highly similar texts within a list and returns the indices
    of the last occurrences of each unique text group. It uses TF-IDF vectorization and cosine
    similarity to compare texts, making it efficient for processing large text collections.

    The algorithm works by comparing each text with all subsequent texts in the list. When texts are
    found to be similar above the given threshold, only the index of the last similar text is kept.
    This is useful for deduplicating test logs, error messages, or any text collections where you
    want to preserve the most recent occurrence of similar content while removing earlier duplicates.

    :param threshold: Similarity threshold in the range [0.0, 1.0].
    :param texts: List of text strings to analyze for uniqueness. Texts should ideally be
        preprocessed (e.g., using preprocess_text_for_similarity) before passing to this function
        for optimal results.

    :return: list[int]: Sorted list of indices representing the last occurrence of each unique text
          group.

    :raises: ValueError in case of empty input text list or if none of the texts has a word or a number, see
        `has_tokens`, since it's not possible to initialize vectorizer in these cases.
    """
    if not texts:
        raise ValueError("Input texts cannot be empty")

    count = len(texts)
    # A single text or equal texts need no vectorizer: equal texts are duplicates, most Test Items have one or two
    # error logs
    if has_tokens(texts[0]) and texts.count(texts[0]) == count:
        return [count - 1]
    matrix = _calculate_tfidf_matrix(texts, use_idf=True)
    # Similarities of a batch of texts with all texts at once instead of one `cosine_similarity` call per text
    batch_start = -1
    similarity = np.empty((0, count))
    result: set[int] = set()
    for i in range(count - 1):
        if i in result:
            continue
        if i >= batch_start + len(similarity):
            batch_start = i
            similarity = cosine_similarity(matrix[i : i + DEDUP_BATCH_SIZE], matrix)
        hits = np.flatnonzero(similarity[i - batch_start, i + 1 :] >= threshold)
        result.add(i + 1 + int(hits[-1]) if len(hits) else i)
    result.add(count - 1)
    return sorted(result)


def calculate_similarity_by_values(first_field: str, second_field: str) -> float:
    """Calculate overlap-based similarity for two space-separated value strings.

    The function splits both input strings on whitespace, normalizes tokens by trimming and
    lowercasing, and performs one-to-one greedy matching between tokens from the longer list
    (base) and the shorter list (compared). Each token in the compared list can be matched at most
    once. The similarity is defined as:

        similarity = (common / M) * (1 - different / M)

    where M is max(len(first_tokens), len(second_tokens)); ``common`` is the number of matched
    tokens, and ``different`` is the number of base tokens that had no match. If either input has no
    non-empty tokens, the function returns 0.0. The result is in the range [0.0, 1.0].

    :param str first_field: Space-separated values from the first input string.
    :param str second_field: Space-separated values from the second input string.
    :return: Overlap similarity penalized by unmatched tokens, in [0.0, 1.0].
    :rtype: float

    Examples:
    - "1 2 3" vs "2 3 4" -> common = 2, different = 1, M = 3 -> (2/3) * (1 - 1/3) = 4/9 ≈ 0.444.
    - "" vs "a" -> 0.0.

    Notes:
    - Comparison is case-insensitive and ignores empty tokens.
    - Duplicate tokens are matched greedily at most once (multiset-like behavior).
    """
    rq_values = [f for f in first_field.split(" ") if f.strip()]
    rs_values = [f for f in second_field.split(" ") if f.strip()]
    if not rq_values or not rs_values:
        return 0.0
    max_value_number = max(len(rq_values), len(rs_values))
    if len(rq_values) > len(rs_values):
        base_values = rq_values
        compared_values = rs_values
    else:
        base_values = rs_values
        compared_values = rq_values
    common_value_number = 0
    different_value_number = 0
    for base_value in base_values:
        found = False
        for i, compare_value in enumerate(compared_values):
            if base_value.strip().lower() == compare_value.strip().lower():
                common_value_number += 1
                del compared_values[i]
                found = True
                break
        if not found:
            different_value_number += 1
    return (common_value_number / max_value_number) * (1 - (different_value_number / max_value_number))
