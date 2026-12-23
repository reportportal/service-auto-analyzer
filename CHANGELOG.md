# Changelog

## [Unreleased]
### Added
- Test Items are indexed with an `error_hash` field, a stateless identity of the failure built from exception messages, exceptions and status codes; the field is added to existing indices automatically, by @HardNorth
- `ANALYZER_HASH_MATCH_SAME_TEST` config parameter to analyze a Test Item by the latest runs of the same test case failed with the same error before Gradient Boosting, disabled by default, by @HardNorth
- `ANALYZER_HASH_MATCH_ANY_TEST` config parameter to analyze a Test Item by the latest Test Items of any test case failed with the same error, if they all agree, disabled by default, by @HardNorth
- Requests of different projects are processed in parallel by a pool of worker processes, while requests of one project are still processed one at a time, in publish order, by @HardNorth
- `ANALYZER_WORKERS`, `ANALYZER_TRAIN_WORKERS`, `ANALYZER_MAX_QUEUED_TASKS` and `ANALYZER_MAX_QUEUED_BYTES` config parameters, by @HardNorth
- `ANALYZER_WORKERS=0` or `ANALYZER_TRAIN_WORKERS=0` stops consuming the queue, so two instances can split the `all` and `train` queues between them, by @HardNorth
- `DATASTORE_PATH` config parameter for the `filesystem` datastore type, the same as in other ReportPortal services, by @HardNorth
- PostgreSQL storage of indexed Test Items as an alternative to OpenSearch, switched with the `RP_DB_TYPE` config parameter and configured with the same `RP_DB_HOST`, `RP_DB_PORT`, `RP_DB_USER`, `RP_DB_PASS` and `RP_DB_NAME` parameters as ReportPortal API service: the analyzer creates its own schema (`RP_DB_SCHEMA`, `analyzer` by default) with tables shared by all projects, and searches them with PostgreSQL full-text search, by @HardNorth
- `ES_BOOST_MA` defaults to `0.5` with PostgreSQL: PostgreSQL adds the boost as it is to a log text score which differs by at most `0.8` between matching logs, so a larger boost lets manually analyzed Test Items of other tests push out textually closer auto-analyzed ones; it only breaks ties between equal texts, by @HardNorth
### Changed
- PostgreSQL storage is faster and takes less server memory: new Test Items are indexed without the search for replaced rows, rows are inserted with one cached statement, cluster queries are built once per shape and run on several connections, searches skip transaction round trips, and a connection keeps 10 prepared statements instead of 100, by @DzmitryHumianiuk
- Similar logs of a Test Item are dropped with one similarity matrix instead of a comparison per log, and without a vectorizer for a single or repeated log, by @DzmitryHumianiuk
- Auto-analysis runs as a chain of handlers, each of which analyzes the Test Items it can and passes the rest on, by @HardNorth
- AMQP message processing moved to an asyncio coordinator on `aio-pika`: a hung task restarts only the worker which runs it, by @HardNorth
- `index`, `analyze` and `namespace_finder` requests with launches of several projects are split and processed per project, by @HardNorth
- Health check endpoint moved to `aiohttp`, it reports workers, queued requests and memory budget, and checks the database, OpenSearch or PostgreSQL, in the background, by @HardNorth
- The service handles `SIGTERM` and shuts down gracefully, by @HardNorth
- Services return replies, which the coordinator publishes: workers don't connect to RabbitMQ, so they don't lose idle connections and don't re-declare exchanges, by @HardNorth
- The analyzer doesn't declare the `analyzer-reply` exchange before publishing analysis results: ReportPortal owns it, and the declaration with other settings was rejected by the broker, by @HardNorth
- Matched logs of a found Test Item, including the request and relevant logs of a suggestion, are chosen by a log match score calculated by the analyzer instead of the OpenSearch score: it favors long matching logs over equal short ones and tolerates reworded messages, by @HardNorth
- `esScore` of a suggestion is the sum of log match scores of all pairs of request and found logs, multiplied by 100 and rounded down, instead of the OpenSearch score: the analyzer doesn't read search engine scores anymore, by @HardNorth
- Log fields which are read, but never searched, are not indexed in new indices: they are only stored, which makes indices smaller and indexing faster; `logs.message` and `logs.detected_message_extended` are among them since searches use the same fields for Auto-analysis and suggestions, and the search of similar "To Investigate" logs doesn't score them, by @HardNorth
- Database and object storage access is asynchronous: every worker process runs one event loop for its whole life and still processes one request at a time; OpenSearch is accessed with `AsyncOpenSearch`, PostgreSQL with `asyncpg` driver, OpenDAL datastore types with its async operator, by @HardNorth
- `s3` datastore type uses `aiobotocore` client instead of `boto3`, by @HardNorth
- Auto-analysis predicts a batch of request Test Items while the next batch is searched, which makes analysis ~5–8% faster, by @HardNorth
- `ES_TURN_OFF_SSL_VERIFICATION` config parameter turns off SSL certificates verification of the `aiohttp` based OpenSearch client, instead of switching the connection class, by @HardNorth
- Dates and times anywhere in a log, the starting one too, are replaced with a tag, as numbers are, instead of removing only the one which starts the log: logs which differ only in them are the same for search and clustering, cluster messages show them as `[EXCLUDED DATETIME]`, by @HardNorth
- Suggestions search by the same log fields as Auto-analysis: `detected_message_without_params_extended` with all log lines, instead of `detected_message_extended`, and `message_extended` otherwise; Auto-analysis searches by `message_extended` instead of `message` when the number of log lines is limited. Logs which differ only in numbers are the same for both searches, by @HardNorth
### Deprecated
- `minio` datastore type, use `s3` instead: `minio` is the `s3` type with the defaults of the MinIO container, by @HardNorth
- `FILESYSTEM_DEFAULT_PATH` config parameter, use `DATASTORE_PATH` instead: it's used only if `DATASTORE_PATH` is not set. A deployment which sets a shared `DATASTORE_PATH` together with `FILESYSTEM_DEFAULT_PATH` for the analyzer must set the analyzer's `DATASTORE_PATH` to the old `FILESYSTEM_DEFAULT_PATH` value, otherwise the analyzer doesn't see the data it saved before, by @HardNorth
### Removed
- `flask`, `flask-cors` and `Flask-WTF` dependencies, by @HardNorth
- `minio` and `boto3` dependencies, the MinIO client: `minio` datastore type is served by the `s3` client, by @HardNorth
- Unused `unique_id`, `logs.message_words_number`, `logs.found_exceptions_extended`, `logs.paths`, `logs.message_lines` and `logs.message_for_clustering` fields are not stored in indices anymore, by @HardNorth
### Fixed
- Custom model probability chooses the custom model for the exact share of projects: `0.0` for none of them, `0.5` for a half, previously one percent more, by @HardNorth
- Model info of analysis results of global models includes the model folder, as of custom models, by @HardNorth
- Model trainings compare the new model with the custom model of the project, if it has one, instead of always with the global model; defect type model training keeps the labels of the custom model the new one doesn't improve, by @HardNorth
- With `DISABLE_TRAIN=true` the `train` queue had no consumer and could grow forever, now its messages are discarded, by @HardNorth
- `namespace_finder` requests with launches of several projects saved namespaces of all of them under the last project, by @HardNorth
- Deprecated `ANALYZER_BINSTORE_TYPE` config parameter was ignored, now it's used if `DATASTORE_TYPE` is not set, by @HardNorth

## [6.0.2]
### Fixed
- AMQP connection errors in some rare cases, by @HardNorth
- Issue [#kubernetes/581](https://github.com/reportportal/kubernetes/issues/581): Memory leak on healthcheck calls, by @HardNorth

## [6.0.1]
### Fixed
- Several catastrophic backtracking issues in data preparation RegExes, by @HardNorth

## [6.0.0]
### Added
- `ANALYZER_QUERY_TERMS_BUDGET` config parameter to limit the number of message terms in one Test Item query, by @HardNorth
- OpenDAL datastore client with `s3-compatible`, `aws-s3`, `azure` and `gcs` datastore types, compatible with ReportPortal API service configuration, by @HardNorth
- `DATASTORE_AZURE_*`, `DATASTORE_GCS_*` and `DATASTORE_OPENDAL_OPTIONS` config parameters for OpenDAL datastore types, by @HardNorth
### Changed
- Log Item-centric storage approach changed to Test Item-centric one, by @HardNorth
- Status code detection improved, by @HardNorth
- Auto-analysis, suggestions and model training search for similar Test Items by all their logs in one query, by @HardNorth
- Gradient Boosting featurization and prediction are Test Item-centric now, by @HardNorth
- New Gradient Boosting feature set, independent of search engine specifics, by @HardNorth
- `nltk` updated to `3.10.3` to address vulnerabilities, by @HardNorth
- The analyzer doesn't declare the `analyzer-reply` exchange before publishing analysis results: ReportPortal owns it, and the declaration with other settings was rejected by the broker, by @HardNorth
- Model training searches for similar Test Items in batches of `ANALYZER_QUERY_BATCH_SIZE` queries instead of one request per Test Item, by @HardNorth
- Log deletion by IDs removes logs on the OpenSearch side with an update by query instead of fetching Test Items with a scroll and rewriting them, and returns the number of changed Test Items, by @HardNorth
### Fixed
- The indexing log message reported the number of indexed Test Items as seconds, by @HardNorth
- With `DISABLE_TRAIN=true` the `train` queue had no consumer and could grow forever, now its messages are discarded, by @HardNorth
- [Issue #279](https://github.com/reportportal/service-auto-analyzer/issues/279): Health check and read-only index recovery now use the OpenSearch client and honor `ES_VERIFY_CERTS`, `ES_CA_CERT`, `ES_CLIENT_CERT` and `ES_CLIENT_KEY`, by @HardNorth

## [5.15.8]
### Fixed
- Issue [#295](https://github.com/reportportal/service-auto-analyzer/issues/295): Excessive connection creation, by @HardNorth
- Issue [#kubernetes/581](https://github.com/reportportal/kubernetes/issues/581): Memory leak on healthcheck calls, by @HardNorth

## [5.15.7]
### Fixed
- Several catastrophic backtracking issues in data preparation RegExes, by @HardNorth

## [5.15.6]
### Fixed
- `Boto3Client.get_folder_objects` now returns items exactly on the same depth as requested folder (not recursive), by @HardNorth
### Changed
- `nltk` updated to `3.10.3` to address vulnerabilities, by @HardNorth

## [5.15.5]
### Changed
- Base image update: switch on DHI Python 3.12, by @HardNorth
- The service now replies in a separate exchange and queue, by @HardNorth

## [5.15.4]
### Changed
- Adjust HEX detection, by @HardNorth

## [5.15.3]
### Fixed
- A catastrophic backtracking issue in paths extraction RegExes, by @HardNorth

## [5.15.2]
### Added
- Removing HEX addresses from on message processing as junk data, by @HardNorth
- `DISABLE_TRAIN` config flag, by @HardNorth

## [5.15.1]
### Changed
- Base image update, by @HardNorth

## [5.15.0]
### Added
- S3 buckets support with `boto3` client (with handling instance roles, etc.), by @HardNorth
### Changed
- Exception retry logic was moved from `Worker` class to `ProcessAmqpRequestHandler.__process_result` method, by @HardNorth
- `Worker` class moved from `app.amqp.amqp_handler.py` module to `app.commons.processing` module, by @HardNorth
- Data storing properties were reworked, by @HardNorth
- Python version updated to `3.12`, by @HardNorth
- OpenSearch client updated on `opensearch-py` of version `3.1.0`, by @HardNorth
- `urllib3` dependency updated to version `2.6.0`, by @HardNorth
### Fixed
- Fix TypeError in logging when 'correlation_id' passed explicitly with kwargs, by @HardNorth

## [5.14.6]
### Changed
- `ProcessAmqpRequestHandler` skips retrying of `Input X contains NaN` errors on model training now, by @HardNorth

## [5.14.5]
### Added
- Newly trained suggestion model, by @HardNorth
### Fixed
- Text similarity calculation doesn't use IDF now, to be less confusing for users, by @HardNorth

## [5.14.4]
### Added
- `_is_analyzed_manually` feature in `BoostingFeaturizer` class, by @HardNorth
- Newly trained models, by @HardNorth
### Fixed
- Text similarity calculation for cases when a text contains only stop words, by @HardNorth
### Changed
- Refactor request calling in `esclient` class, by @HardNorth
- Text similarity calculation logic replaced with less sophisticated one, by @HardNorth
- Comparison logic of `potential_status_codes` and `only_numbers` fields, by @HardNorth
### Removed
- `potential_status_codes` field from minimal threshold validation as it unreliable, by @HardNorth
- Similarity weights model, by @HardNorth

## [5.14.3]
### Fixed
* Base URL generation with credentials for ES/OS health check and indices endpoints, by @HardNorth in https://github.com/reportportal/service-auto-analyzer/pull/216

## [5.14.2]
### Added
- Ability to use different ML models for Suggestions, by @HardNorth
- Ability to switch ML model for Suggestions with `ML_MODEL_FOR_SUGGESTIONS` environment variable, by @HardNorth
### Changed
- Handling of AMQP messages now moved to separate processes: "train" (only for model training) and "main" (for all other messages), by @HardNorth
- Handling of AMQP messages now performed in two separate queues: `train` and `all`, by @HardNorth
- Handling of AMQP messages now performed in strict order, by @HardNorth
- Analyzer exchange type is changed to `fanout`, by @HardNorth
- Many logging messages were refactored and improved, by @HardNorth
- Choosing custom/global ML model now performed by Launch ID hash only, by @HardNorth
### Fixed
- 11 Sonar issues, by @HardNorth
### Removed
- `ANALYZER_ENABLE_MEMORY_DUMP` environment variable due to security reasons, by @HardNorth
- `analyzer-train` service, as it is no longer needed, by @HardNorth

## [5.14.1]
### Added
- `ES_BOOST_MA` environment variable to boost manually analyzed test cases in ES, by @HardNorth
### Changed
- AMQP exchange declaration now performs on every connection, to avoid issues with exchange not being declared on RabbitMQ restarts, by @HardNorth
- `ES_BOOST_AA` environment variable default value changed to `0.0`, by @HardNorth
- `ES_TIME_WEIGHT_DECAY` environment variable default value changed to `0.999`, by @HardNorth
- `flask-cors` dependency updated to `6.0.0` to address vulnerabilities, by @HardNorth
### Fixed
- 18 Sonar issues, by @HardNorth

## [5.14.0]
### Added:
- `AMQP_MAX_RETRY_TIME`, `AMQP_INITIAL_RETRY_INTERVAL`, `AMQP_BACKOFF_FACTOR`, `AMQP_HEARTBEAT_INTERVAL` environment variables to configure AMQP client, by @HardNorth
- `ANALYZER_ENABLE_MEMORY_DUMP` environment variable to print memory dump on health check calls for debugging purpose, by @HardNorth
### Changed
- AMQP client was rewritten to better handle connection issues, by @HardNorth
- `uWSGI` version updated to `2.0.29`, by @HardNorth
- Improved the way of URL and path extraction on data preparation stage, by @HardNorth
### Fixed
- 4 Sonar issues, by @HardNorth

## [5.13.2]
### Fixed
- Issue [#196](https://github.com/reportportal/service-auto-analyzer/issues/196): Analyzer picks all path tokens as bucket name except the first one, by @HardNorth

## [5.13.1]
### Fixed
- Data storing permissions and path issues for Filesystem binary storage type, by @HardNorth

## [5.13.0]
### Added:
- Issue [#149](https://github.com/reportportal/service-auto-analyzer/issues/149): Support of single bucket binary storage, by @HardNorth
### Changed
- Dockerfile updated to use `ubi9` as base image, by @raikbitters
- Dependency versions updated to address vulnerabilities, by @HardNorth
### Fixed
- Unique error view, by @HardNorth

## [5.12.0]
### Added:
- Message-through logging with Correlation ID, to ease debugging and understanding of logs, by @HardNorth

### Updated:
- Refactoring: data-preparation logic joined and put into common place, by @HardNorth
- Refactoring: model train logic standardized and prepared for future join, by @HardNorth
- Lots of type annotations added, by @HardNorth

### Fixed
- Re-train logic. Custom re-trained models for big enough projects do not affect negatively auto-analysis now, by @HardNorth
- CVE addressed: CVE-2023-45853, CVE-2023-6246, CVE-2023-6779, CVE-2023-6780, CVE-2023-49468, CVE-2023-49467, CVE-2023-49465

## [5.11.0]
### Added
- `MINIO_USE_TLS` environment variable to address [Issue #136](https://github.com/reportportal/service-auto-analyzer/issues/136), by @HardNorth
- `CURRENT_AND_THE_SAME_NAME` and `PREVIOUS_LAUNCH` analyze options handling, by @HardNorth
- `launch_number` data parameter indexing and usage, by @HardNorth
- `previousLaunchId` request parameter handling, by @HardNorth
### Changed
- Suggestions now do not hide other launches, which do not suite Analyzer configuration, just put them lower in priority, by @HardNorth


## [5.10.0]
### Changed
- Global structure update
- Deprecated `unique_id` field changed to `test_case_hash`, by @HardNorth
- `ES_BOOST_UNIQUE_ID` environment variable renamed to `ES_BOOST_TEST_CASE_HASH`, by @HardNorth

## [5.7.2]
