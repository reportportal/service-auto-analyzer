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
from collections import Counter
from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, computed_field

from app.commons.model.db import Hit
from app.commons.model.ml import ModelType
from app.commons.model.test_item_index import TestItemIndexData

ERROR_LOGGING_LEVEL: int = 40000


class DbType(str, Enum):
    """Type of the database which stores Test Items, see `app.db.db_access_factory`."""

    OPENSEARCH = "opensearch"
    POSTGRESQL = "postgresql"


def timestamp_factory() -> tuple[int, int, int, int, int, int, int]:
    now = datetime.now().timetuple()
    return now[0], now[1], now[2], now[3], now[4], now[5], now[6]


class AnalyzerConf(BaseModel):
    """Analyzer config object"""

    analyzerMode: str = "ALL"
    minShouldMatch: int = 80
    numberOfLogLines: int = -1
    isAutoAnalyzerEnabled: bool = True
    indexingRunning: bool = True
    allMessagesShouldMatch: bool = False
    searchLogsMinShouldMatch: int = 95
    uniqueErrorsMinShouldMatch: int = 95
    numberOfLogsToIndex: int = 20
    minimumLogLevel: int = ERROR_LOGGING_LEVEL
    similarityThresholdToDrop: float = 0.95
    searchScoreMode: str = "avg"


class ApplicationConfig(BaseModel):
    """General application config object"""

    esHost: str = ""
    esUser: str = ""
    esPassword: str = ""
    esVerifyCerts: bool = False
    esUseSsl: bool = False
    esSslShowWarn: bool = False
    esCAcert: str = ""
    esClientCert: str = ""
    esClientKey: str = ""
    esChunkNumber: int = 1000
    esChunkNumberUpdateClusters: int = 500
    esProjectIndexPrefix: str = ""
    dbType: DbType = DbType.OPENSEARCH
    dbHost: str = "postgres"
    dbPort: int = 5432
    dbUser: str = "rpuser"
    dbPassword: str = ""
    dbName: str = "reportportal"
    dbSchema: str = "analyzer"

    debugMode: bool = False
    logLevel: str = "DEBUG"

    disableTrain: bool = False

    amqpUrl: str = ""
    amqpExchangeName: str = "analyzer"
    amqpExchangeType: str = "fanout"
    amqpHeartbeatInterval: int = 30
    amqpInitialRetryInterval: int = 1
    amqpMaxRetryTime: int = 300
    amqpBackoffFactor: int = 2
    amqpHandlerMaxRetries: int = 3
    amqpHandlerTaskTimeout: int = 600
    analyzerResponseExchange: str = "analyzer-reply"
    analyzerResponseQueue: str = "analysis.matches"

    analyzerWorkers: int = 2
    analyzerTrainWorkers: int = 1
    analyzerMaxQueuedTasks: int = 50
    analyzerMaxQueuedBytes: int = 256 * 1024 * 1024

    analyzerHttpPort: int = 5001
    analyzerPathToLog: str = "/tmp/config.log"
    analyzerPriority: int = 1
    analyzerIndex: bool = True
    analyzerLogSearch: bool = True
    analyzerSuggest: bool = True
    analyzerCluster: bool = True
    turnOffSslVerification: bool = False
    appVersion: str = ""

    datastoreEndpoint: str | None = None
    datastoreType: str = "filesystem"
    datastoreAccessKey: str | None = None
    datastoreSecretKey: str | None = None
    datastoreRegion: str | None = None
    datastoreBucketPrefix: str = "prj-"
    datastoreBucketPostfix: str = ""
    datastoreDefaultBucketName: str = "rp-bucket"
    datastoreAzureAccountName: str | None = None
    datastoreAzureAccountKey: str | None = None
    datastoreAzureEndpoint: str | None = None
    datastoreAzureContainer: str | None = None
    datastoreGcsBucket: str | None = None
    datastoreGcsCredentialsPath: str | None = None
    datastoreGcsEndpoint: str | None = None
    datastoreOpendalOptions: dict[str, str] = {}
    filesystemDefaultPath: str = "storage"


class SearchConfig(BaseModel):
    """Configuration object for full-text search engine and auto-analysis."""

    MinShouldMatch: str = "80%"
    BoostAA: float = 0.0
    BoostMA: float = 5.0
    BoostLaunch: float = 2.0
    BoostTestCaseHash: float = 2.0
    MaxQueryTerms: int = 50
    MinWordLength: int = 2
    TimeWeightDecay: float = 0.95
    PatternLabelMinPercentToSuggest: float = 0.9
    PatternLabelMinCountToSuggest: int = 5
    PatternMinCountToSuggest: int = 10
    MaxLogsForDefectTypeModel: int = 10
    ProbabilityForCustomModelSuggestions: float = 0.7
    ProbabilityForCustomModelAutoAnalysis: float = 0.5
    BoostModelFolder: str = ""
    SuggestBoostModelFolder: str = ""
    GlobalDefectTypeModelFolder: str = ""
    SuggestBoostModelFeatures: str = ""  # Overrides model ones if set
    AutoBoostModelFeatures: str = ""  # Overrides model ones if set
    SuggestBoostModelMonotonousFeatures: str = ""  # Overrides model ones if set
    AutoBoostModelMonotonousFeatures: str = ""  # Overrides model ones if set
    MaxSuggestionsNumber: int = 3
    MaxAutoAnalysisItemsToProcess: int = 4000
    # Queries per msearch request. Each in-flight query holds its whole response in memory
    # until its group is consumed, so this trades round trips against peak memory.
    AnalysisQueryBatchSize: int = 20
    # Total number of message terms in one Test Item query, shared across its logs. OpenSearch limits
    # the number of clauses in the whole query (1024 by default), and every term is a clause.
    ItemQueryTermsBudget: int = 800
    # Analyze a Test Item by the latest runs of the same test case failed with the same error, before Gradient Boosting
    HashMatchSameTest: bool = False
    # Analyze a Test Item by the latest Test Items of any test case failed with the same error, if they all agree
    HashMatchAnyTest: bool = False
    DefectTypeModelNumEstimators: int = 5
    SuggestBoostModelNumEstimators: int = 50
    SuggestBoostModelMaxDepth: int = 5
    AutoBoostModelNumEstimators: int = 50
    AutoBoostModelMaxDepth: int = 5
    MlModelForSuggestions: str = ModelType.suggestion.name


class SearchLogInfo(BaseModel):
    """Search log info"""

    logId: int
    testItemId: int
    matchScore: float


class SimilarityResult(BaseModel):
    """Text similarity result object"""

    similarity: float
    both_empty: bool


class RelevantItem(BaseModel):
    """Found Test Item hit, with the request Test Item it was compared to and its comparison metadata"""

    mrHit: Hit[TestItemIndexData]
    compared_item: TestItemIndexData
    original_position: int = -1


class Log(BaseModel):
    """Log object"""

    logId: int
    logLevel: int = 0
    logTime: tuple[int, int, int, int, int, int, int] = Field(default_factory=timestamp_factory)
    message: str
    clusterId: int = 0
    clusterMessage: str = ""


class TestItem(BaseModel):
    """Test item object"""

    testItemId: int
    isAutoAnalyzed: bool
    uniqueId: str = ""
    issueType: str = ""
    issueDescription: str = ""
    originalIssueType: str = ""
    startTime: tuple[int, int, int, int, int, int, int] = Field(default_factory=timestamp_factory)
    endTime: Optional[list[int]] = None
    lastModified: Optional[list[int]] = None
    testCaseHash: int = 0
    testItemName: str = ""
    description: Optional[str] = None
    linksToBts: list[str] = []
    logs: list[Log] = []


class TestItemInfo(BaseModel):
    """Test item info object"""

    testItemId: int = 0
    uniqueId: str = ""
    testCaseHash: int = 0
    clusterId: int = 0
    launchId: int
    launchName: str = ""
    launchNumber: int = 0
    previousLaunchId: int = 0
    testItemName: str = ""
    project: int
    analyzerConfig: AnalyzerConf = AnalyzerConf()
    logs: list[Log] = []


class Launch(BaseModel):
    """Launch object"""

    launchId: int
    project: int
    launchName: str = ""
    launchNumber: int = 0
    previousLaunchId: int = 0
    launchStartTime: tuple[int, int, int, int, int, int, int] = Field(default_factory=timestamp_factory)
    analyzerConfig: AnalyzerConf = AnalyzerConf()
    testItems: list[TestItem] = []
    clusters: dict = {}


class ItemUpdate(BaseModel):
    timestamp: tuple[int, int, int, int, int, int, int] = Field(default_factory=timestamp_factory)
    issueType: str
    issueComment: str = ""


class DefectUpdate(BaseModel):
    """Item update object"""

    project: int | str
    isAutoAnalyzed: bool = False
    itemsToUpdate: dict[int | str, str | ItemUpdate]


class AnalysisResult(BaseModel):
    """Analysis result object"""

    testItem: int
    issueType: str
    relevantItem: int


class SuggestAnalysisResult(BaseModel):
    """Analysis result object"""

    project: int
    testItem: int
    testItemLogId: int
    launchId: int
    launchName: str
    launchNumber: int
    issueType: str
    relevantItem: int
    relevantLogId: int
    isMergedLog: bool = False
    matchScore: float
    resultPosition: int
    esScore: Optional[float] = 0.0
    esPosition: Optional[int] = None
    modelFeatureNames: Optional[str] = None
    modelFeatureValues: Optional[str] = None
    modelInfo: Optional[str] = None
    usedLogLines: int
    minShouldMatch: int
    processedTime: float
    userChoice: int = 0
    methodName: str
    clusterId: int = 0


class CleanIndexStrIds(BaseModel):
    """Clean index object that supports string ids"""

    ids: list[str]
    project: int


class SearchLogs(BaseModel):
    """Search logs object"""

    launchId: int
    launchName: str
    itemId: int
    projectId: int
    filteredLaunchIds: list[int]
    logMessages: list[str]
    analyzerConfig: AnalyzerConf = AnalyzerConf()
    logLines: int


class Response(BaseModel):
    """Response object"""

    acknowledged: bool = False
    error: str = ""
    status: int = 0


class LogExceptionResult(BaseModel):
    """Log object with exceptions"""

    logId: int
    foundExceptions: list[str] = []


class BulkResponse(BaseModel):
    """Bulk response object"""

    took: int
    errors: bool
    failed_ids: list[str] = []
    items: list[str] = []
    logResults: list[LogExceptionResult] = []
    status: int = 0


class SuggestPatternLabel(BaseModel):
    """Suggested pattern with labels"""

    pattern: str
    totalCount: int
    percentTestItemsWithLabel: float = 0.0
    label: str = ""


class SuggestPattern(BaseModel):
    """Suggest pattern object with 2 lists of suggestions"""

    suggestionsWithLabels: list[SuggestPatternLabel] = []
    suggestionsWithoutLabels: list[SuggestPatternLabel] = []


class BatchLogInfo(BaseModel):
    analyzerConfig: AnalyzerConf
    testItemId: int
    log_info: dict
    query_type: str
    project: int
    launchId: int
    launchName: str
    launchNumber: int = 0


class AnalysisCandidate(BaseModel):
    analyzerConfig: AnalyzerConf
    testItemId: int
    timeProcessed: float
    candidates: tuple[TestItemIndexData, list[Hit[TestItemIndexData]]]
    candidatesWithNoDefect: Optional[tuple[TestItemIndexData, list[Hit[TestItemIndexData]]]] = None
    project: int
    launchId: int
    launchName: str
    launchNumber: int = 0


class DeleteLogsRequest(BaseModel):
    """Clean index object"""

    ids: list[int]
    project: int


class DeleteTestItemsRequest(BaseModel):
    """Request payload for deleting Test Items."""

    project: int | str
    itemsToDelete: list[int | str]


class DeleteLaunchesRequest(BaseModel):
    """Request payload for deleting launches."""

    project: int | str
    launch_ids: list[int | str]


class RemoveByDatesRequest(BaseModel):
    """Request payload for removing logs by launch start time."""

    project: int | str
    interval_start_date: str
    interval_end_date: str


class LaunchAnalysisStats(BaseModel):
    """Statistics of the analysis of one launch, reported in the logs as `model_dump(mode="json")`."""

    launch_id: int
    launch_name: str
    project_id: int
    method: str = "auto_analysis"
    number_of_log_lines: int
    min_should_match: int
    module_version: list[str]
    items_to_process: int = 0
    not_found: int = 0
    processed_time: float = 0.0
    model_info: set[str] = Field(default_factory=set)
    # Number of results by the name of the handler which produced them
    handler_results: Counter[str] = Field(default_factory=Counter)
    errors: list[str] = Field(default_factory=list)
    gathered_at: datetime = Field(default_factory=datetime.now, exclude=True)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def errors_count(self) -> int:
        return len(self.errors)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def gather_date(self) -> str:
        return self.gathered_at.strftime("%Y-%m-%d")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def gather_datetime(self) -> str:
        return self.gathered_at.strftime("%Y-%m-%d %H:%M:%S")
