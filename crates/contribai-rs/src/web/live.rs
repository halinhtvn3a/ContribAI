//! Live hunt-progress page and its read/review/submit API.
//!
//! The dashboard process is separate from `hunt`/`contribute`, so everything
//! here reads the shared SQLite memory (live events, contribution runs, run
//! events) plus the on-disk run artifacts. Writes are limited to the human
//! review decision and the capability-gated draft-PR submission, both routed
//! through the same [`RunExecutor`] guards the CLI uses.

use axum::{
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode},
    response::{Html, Json},
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::core::challenge::ChallengeFinding;
use crate::core::error::{ContribError, Result as CoreResult};
use crate::core::evidence_v3::EvidenceCapsuleV3;
use crate::core::materialization::BaseSnapshot;
use crate::core::models::{Contribution, FileChange, PrResult, Repository};
use crate::core::run::RunState;
use crate::core::task_spec::TaskSpec;
use crate::core::unified_diff;
use crate::exec::workspace::WorkspaceView;
use crate::github::client::GitHubClient;
use crate::orchestrator::review_gate::{ReviewAction, ReviewDecision, RunReviewDecision};
use crate::orchestrator::run_executor::{
    ChallengeInput, OwnedTaskInputs, RepairRequest, RunArtifacts, RunEnvironment, RunExecConfig,
    RunExecutor, RunIssueView, SolverCandidate,
};
use crate::pr::manager::PrManager;

use super::{verify_api_key, ApiKeyQuery, AppState};

/// GET /live — the live hunt-progress page.
pub(crate) async fn live_page() -> Html<&'static str> {
    Html(include_str!("live.html"))
}

#[derive(Deserialize)]
pub(crate) struct LiveEventsParams {
    #[serde(default)]
    after: i64,
    #[serde(default = "default_events_limit")]
    limit: usize,
}

fn default_events_limit() -> usize {
    200
}

#[derive(Deserialize)]
pub(crate) struct LiveRunsParams {
    #[serde(default = "default_runs_limit")]
    limit: usize,
}

fn default_runs_limit() -> usize {
    50
}

fn db_error() -> StatusCode {
    StatusCode::INTERNAL_SERVER_ERROR
}

fn error_json(message: impl Into<String>) -> Json<Value> {
    Json(json!({ "error": crate::core::safe_truncate(&message.into(), 500) }))
}

type ApiError = (StatusCode, Json<Value>);

fn conflict(message: impl Into<String>) -> ApiError {
    (StatusCode::CONFLICT, error_json(message))
}

/// GET /api/live/events?after=<id>&limit=200 — persisted pipeline event feed.
pub(crate) async fn live_events(
    headers: HeaderMap,
    Query(query): Query<ApiKeyQuery>,
    State(state): State<AppState>,
    Query(params): Query<LiveEventsParams>,
) -> Result<Json<Value>, StatusCode> {
    verify_api_key(&headers, query.api_key.as_deref(), &state.api_keys)?;
    let events = state
        .memory
        .get_live_events_after(params.after, params.limit)
        .map_err(|_| db_error())?;
    let last_id = events.last().map(|(id, _)| *id).unwrap_or(params.after);
    let payload: Vec<Value> = events
        .iter()
        .map(|(id, event)| {
            json!({
                "id": id,
                "type": event.event_type,
                "source": event.source,
                "data": event.data,
                "timestamp": event.timestamp,
            })
        })
        .collect();
    Ok(Json(json!({ "events": payload, "last_id": last_id })))
}

/// GET /api/live/runs — v7 contribution runs, newest first.
pub(crate) async fn live_runs(
    headers: HeaderMap,
    Query(query): Query<ApiKeyQuery>,
    State(state): State<AppState>,
    Query(params): Query<LiveRunsParams>,
) -> Result<Json<Value>, StatusCode> {
    verify_api_key(&headers, query.api_key.as_deref(), &state.api_keys)?;
    let runs = state
        .memory
        .list_runs(None, None, params.limit)
        .map_err(|_| db_error())?;
    Ok(Json(json!({
        "submit_enabled": state.submit_github.is_some(),
        "runs": runs,
    })))
}

/// Render the exact candidate diff from recorded preimages/postimages.
fn candidate_diff(contribution: &Contribution) -> unified_diff::DiffBundle {
    let triples: Vec<(String, String, String)> = contribution
        .changes
        .iter()
        .chain(contribution.tests_added.iter())
        .map(|change| {
            (
                change.path.clone(),
                change.original_content.clone().unwrap_or_default(),
                change.new_content.clone(),
            )
        })
        .collect();
    unified_diff::render(&triples)
}

/// GET /api/live/runs/{run_id} — run record, lifecycle events, and evidence.
pub(crate) async fn live_run_detail(
    headers: HeaderMap,
    Query(query): Query<ApiKeyQuery>,
    State(state): State<AppState>,
    Path(run_id): Path<String>,
) -> Result<Json<Value>, StatusCode> {
    verify_api_key(&headers, query.api_key.as_deref(), &state.api_keys)?;
    let run = state
        .memory
        .get_run(&run_id)
        .map_err(|_| db_error())?
        .ok_or(StatusCode::NOT_FOUND)?;
    let events = state
        .memory
        .get_run_events(&run_id)
        .map_err(|_| db_error())?;
    let artifacts = RunArtifacts::load(&state.runs_root, &run_id).map_err(|_| db_error())?;

    let diff = artifacts.contribution.as_ref().map(|contribution| {
        let bundle = candidate_diff(contribution);
        json!({ "text": bundle.text, "truncated": bundle.truncated, "files": bundle.files })
    });
    let contribution = artifacts.contribution.as_ref().map(|c| {
        json!({
            "title": c.title,
            "description": c.description,
            "commit_message": c.commit_message,
            "contribution_type": c.contribution_type.to_string(),
            "branch_name": c.branch_name,
            "files": c.changes.iter().chain(c.tests_added.iter()).map(|ch| json!({
                "path": ch.path,
                "is_new_file": ch.is_new_file,
                "bytes": ch.new_content.len(),
            })).collect::<Vec<_>>(),
        })
    });

    Ok(Json(json!({
        "run": run,
        "events": events,
        "permit": artifacts.permit,
        "materialization": artifacts.materialization,
        "task_spec": artifacts.task_spec,
        "reproduction": artifacts.reproduction,
        "validation": artifacts.validation,
        "challenge": artifacts.challenge,
        "capsule": artifacts.capsule,
        "review_surface": artifacts.review_surface,
        "contribution": contribution,
        "diff": diff,
        "submit_enabled": state.submit_github.is_some(),
    })))
}

#[derive(Deserialize)]
pub(crate) struct ReviewBody {
    decision: String,
    #[serde(default)]
    fingerprint: Option<String>,
    #[serde(default)]
    reason: Option<String>,
}

/// POST /api/live/runs/{run_id}/review — record the human review decision.
///
/// Approval binds the exact candidate fingerprint the page displayed; a
/// mismatch or a truncated diff fails closed. The decision then flows through
/// the same executor review gate the CLI uses.
pub(crate) async fn review_run(
    headers: HeaderMap,
    Query(query): Query<ApiKeyQuery>,
    State(state): State<AppState>,
    Path(run_id): Path<String>,
    Json(body): Json<ReviewBody>,
) -> Result<Json<Value>, ApiError> {
    verify_api_key(&headers, query.api_key.as_deref(), &state.api_keys)
        .map_err(|status| (status, error_json("API key required")))?;

    let run = state
        .memory
        .get_run(&run_id)
        .map_err(|_| (db_error(), error_json("run lookup failed")))?
        .ok_or_else(|| (StatusCode::NOT_FOUND, error_json("run not found")))?;
    if run.state != RunState::ReadyForReview {
        return Err(conflict(format!(
            "run is not awaiting review (state {})",
            run.state.as_str()
        )));
    }

    let artifacts = RunArtifacts::load(&state.runs_root, &run_id)
        .map_err(|_| (db_error(), error_json("artifacts unreadable")))?;
    let capsule = artifacts
        .capsule
        .as_ref()
        .ok_or_else(|| conflict("evidence capsule missing — nothing to review"))?;

    let decision = match body.decision.as_str() {
        "approve" => {
            let fingerprint = body
                .fingerprint
                .as_deref()
                .filter(|fp| !fp.is_empty())
                .ok_or_else(|| {
                    (
                        StatusCode::BAD_REQUEST,
                        error_json("approval must carry the reviewed candidate fingerprint"),
                    )
                })?;
            if run.candidate_fingerprint.as_deref() != Some(fingerprint)
                || capsule.contribution_fingerprint != fingerprint
            {
                return Err(conflict(
                    "candidate changed since this page was loaded — reload and review the exact candidate again",
                ));
            }
            if let Some(contribution) = artifacts.contribution.as_ref() {
                if candidate_diff(contribution).truncated {
                    return Err(conflict(
                        "candidate diff is truncated here; review the full candidate in the CLI before approving",
                    ));
                }
            }
            RunReviewDecision {
                decision: ReviewDecision::new(ReviewAction::Approve).with_reason(
                    body.reason.unwrap_or_else(|| {
                        "human approved exact candidate from live dashboard".into()
                    }),
                ),
                approved_fingerprint: Some(fingerprint.to_string()),
            }
        }
        "reject" => RunReviewDecision {
            decision: ReviewDecision::new(ReviewAction::Reject).with_reason(
                body.reason
                    .unwrap_or_else(|| "human rejected candidate from live dashboard".into()),
            ),
            approved_fingerprint: None,
        },
        other => {
            return Err((
                StatusCode::BAD_REQUEST,
                error_json(format!(
                    "unknown decision {other:?}; expected approve or reject"
                )),
            ));
        }
    };

    let env = WebRunEnv {
        github: None,
        decision: Some(decision),
    };
    let executor = RunExecutor::new(
        &state.memory,
        &env,
        RunExecConfig {
            runs_root: state.runs_root.clone(),
            ..Default::default()
        },
    );
    let updated = executor
        .review(&run_id)
        .await
        .map_err(|e| conflict(e.to_string()))?;
    Ok(Json(json!({ "run": updated })))
}

/// POST /api/live/runs/{run_id}/submit — open the draft PR upstream.
///
/// Requires the explicit `--allow-submit` capability grant on the web server
/// plus an approved run whose reviewed fingerprint still matches. All
/// evidence, permit, and live-consent checks run inside the executor/PrManager
/// write path — this handler adds no bypass.
pub(crate) async fn submit_run(
    headers: HeaderMap,
    Query(query): Query<ApiKeyQuery>,
    State(state): State<AppState>,
    Path(run_id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    verify_api_key(&headers, query.api_key.as_deref(), &state.api_keys)
        .map_err(|status| (status, error_json("API key required")))?;
    let github = state.submit_github.as_ref().ok_or_else(|| {
        (
            StatusCode::FORBIDDEN,
            error_json(
                "submission capability not granted — restart web-server with --allow-submit",
            ),
        )
    })?;

    let env = WebRunEnv {
        github: Some(github),
        decision: None,
    };
    let executor = RunExecutor::new(
        &state.memory,
        &env,
        RunExecConfig {
            runs_root: state.runs_root.clone(),
            submit_capable: true,
            ..Default::default()
        },
    );
    let updated = executor
        .submit(&run_id)
        .await
        .map_err(|e| conflict(e.to_string()))?;
    Ok(Json(json!({ "run": updated })))
}

/// Minimal [`RunEnvironment`] for dashboard-driven review and submission.
///
/// Only the two operations a human decision needs are wired; every other
/// lifecycle operation fails closed so the web process can never drive
/// discovery, solving, or validation.
struct WebRunEnv<'a> {
    github: Option<&'a GitHubClient>,
    decision: Option<RunReviewDecision>,
}

fn unsupported(operation: &str) -> ContribError {
    ContribError::Config(format!(
        "web dashboard environment does not support {operation}"
    ))
}

#[async_trait::async_trait]
impl RunEnvironment for WebRunEnv<'_> {
    async fn fetch_consent_manifest(&self, _repo: &str, _path: &str) -> CoreResult<Option<String>> {
        Err(unsupported("fetch_consent_manifest"))
    }

    async fn fetch_issue(&self, _repo: &str, _issue: i64) -> CoreResult<RunIssueView> {
        Err(unsupported("fetch_issue"))
    }

    async fn fetch_repository(&self, repo: &str) -> CoreResult<Repository> {
        let github = self.github.ok_or_else(|| unsupported("fetch_repository"))?;
        let (owner, name) = repo
            .split_once('/')
            .ok_or_else(|| ContribError::Config(format!("invalid repository {repo}")))?;
        github.get_repo_details(owner, name).await
    }

    async fn attest_base_sha(&self, _repo: &str, _issue: Option<i64>) -> CoreResult<String> {
        Err(unsupported("attest_base_sha"))
    }

    async fn fetch_base_snapshot(&self, _repo: &str, _base_sha: &str) -> CoreResult<BaseSnapshot> {
        Err(unsupported("fetch_base_snapshot"))
    }

    async fn task_inputs(&self, _repo: &str, _issue: Option<i64>) -> CoreResult<OwnedTaskInputs> {
        Err(unsupported("task_inputs"))
    }

    async fn solve(
        &self,
        _repo: &str,
        _spec: &TaskSpec,
        _workspace: &WorkspaceView<'_>,
    ) -> CoreResult<SolverCandidate> {
        Err(unsupported("solve"))
    }

    async fn repair(
        &self,
        _repo: &str,
        _spec: &TaskSpec,
        _request: &RepairRequest<'_>,
    ) -> CoreResult<Vec<FileChange>> {
        Err(unsupported("repair"))
    }

    async fn challenge(
        &self,
        _repo: &str,
        _spec: &TaskSpec,
        _input: &ChallengeInput<'_>,
    ) -> CoreResult<Vec<ChallengeFinding>> {
        Err(unsupported("challenge"))
    }

    async fn human_review(
        &self,
        _contribution: &Contribution,
        _repo_name: &str,
        _evidence: &EvidenceCapsuleV3,
    ) -> CoreResult<RunReviewDecision> {
        self.decision
            .clone()
            .ok_or_else(|| unsupported("human_review"))
    }

    async fn submit(
        &self,
        contribution: &Contribution,
        repo: &Repository,
        evidence: &EvidenceCapsuleV3,
        run: &crate::core::run::ContributionRun,
        permit: &crate::core::admission::ContributionPermit,
    ) -> CoreResult<PrResult> {
        let github = self.github.ok_or_else(|| unsupported("submit"))?;
        let mut manager = PrManager::new(github);
        manager
            .create_pr_with_evidence_v3(contribution, repo, evidence, run, permit)
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::run::ContributionRun;
    use crate::orchestrator::memory::Memory;
    use chrono::{Duration, Utc};
    use std::sync::Arc;

    const SHA: &str = "0123456789abcdef0123456789abcdef01234567";

    fn state_with_runs() -> AppState {
        let memory = Memory::open_in_memory().unwrap();
        let run =
            ContributionRun::new("owner/repo", Some(7), SHA, Utc::now() + Duration::hours(24));
        memory.insert_run(&run).unwrap();
        AppState {
            memory: Arc::new(memory),
            version: crate::VERSION,
            api_keys: Vec::new(),
            webhook_secret: None,
            runs_root: std::env::temp_dir().join("contribai-live-tests"),
            submit_github: None,
        }
    }

    #[tokio::test]
    async fn live_runs_lists_persisted_runs() {
        let state = state_with_runs();
        let Json(value) = live_runs(
            HeaderMap::new(),
            Query(ApiKeyQuery { api_key: None }),
            State(state),
            Query(LiveRunsParams { limit: 10 }),
        )
        .await
        .unwrap();
        assert_eq!(value["submit_enabled"], false);
        assert_eq!(value["runs"].as_array().unwrap().len(), 1);
        assert_eq!(value["runs"][0]["state"], "discovered");
    }

    #[tokio::test]
    async fn live_events_require_api_key_when_configured() {
        let mut state = state_with_runs();
        state.api_keys = vec!["secret".into()];
        let result = live_events(
            HeaderMap::new(),
            Query(ApiKeyQuery { api_key: None }),
            State(state),
            Query(LiveEventsParams {
                after: 0,
                limit: 10,
            }),
        )
        .await;
        assert_eq!(result.unwrap_err(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn review_rejects_run_not_awaiting_review() {
        let state = state_with_runs();
        let run_id = state.memory.list_runs(None, None, 1).unwrap()[0]
            .run_id
            .clone();
        let result = review_run(
            HeaderMap::new(),
            Query(ApiKeyQuery { api_key: None }),
            State(state),
            Path(run_id),
            Json(ReviewBody {
                decision: "approve".into(),
                fingerprint: Some("abc".into()),
                reason: None,
            }),
        )
        .await;
        let (status, _) = result.unwrap_err();
        assert_eq!(status, StatusCode::CONFLICT);
    }

    #[tokio::test]
    async fn submit_without_capability_fails_closed() {
        let state = state_with_runs();
        let run_id = state.memory.list_runs(None, None, 1).unwrap()[0]
            .run_id
            .clone();
        let result = submit_run(
            HeaderMap::new(),
            Query(ApiKeyQuery { api_key: None }),
            State(state),
            Path(run_id),
        )
        .await;
        let (status, body) = result.unwrap_err();
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert!(body.0["error"].as_str().unwrap().contains("--allow-submit"));
    }

    #[tokio::test]
    async fn detail_returns_run_and_events() {
        let state = state_with_runs();
        let run_id = state.memory.list_runs(None, None, 1).unwrap()[0]
            .run_id
            .clone();
        let Json(value) = live_run_detail(
            HeaderMap::new(),
            Query(ApiKeyQuery { api_key: None }),
            State(state),
            Path(run_id.clone()),
        )
        .await
        .unwrap();
        assert_eq!(value["run"]["run_id"], run_id.as_str());
        assert!(value["events"].as_array().unwrap().is_empty());
        assert!(value["diff"].is_null());
    }
}
