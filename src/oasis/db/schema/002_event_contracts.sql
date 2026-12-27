-- Preserve all v1 rows. The migration runner checks foreign keys before commit.
CREATE TABLE run_v2 (
  run_id            TEXT PRIMARY KEY,
  task_id           TEXT NOT NULL REFERENCES task(task_id),
  job_id            TEXT,
  arm               TEXT NOT NULL,      -- vanilla_fixed | single_agent | captainagent
                                        -- | tce_only | rbe_only | monitor_only
                                        -- | tce_rbe | full | oracle
  seed              INTEGER NOT NULL,
  framework         TEXT NOT NULL,      -- langgraph | autogen
  mode              TEXT NOT NULL CHECK (mode IN ('live','replay')),
  budget_json       TEXT NOT NULL,      -- {max_tokens,max_cost_usd,max_wall_seconds,max_calls}
  status            TEXT NOT NULL,      -- queued|running|completed|halted_budget|failed|cancelled
  status_detail     TEXT,
  started_at        TEXT,
  ended_at          TEXT,
  total_tokens      INTEGER DEFAULT 0,
  total_cost_usd    REAL    DEFAULT 0,
  total_calls       INTEGER DEFAULT 0,
  wall_ms           INTEGER,
  supervision_tokens INTEGER DEFAULT 0,
  supervision_cost_usd REAL DEFAULT 0,
  orchestration_ms  INTEGER,            -- NFR-1: compute only, excludes judge network time
  quality_composite REAL,
  compliant_all     INTEGER,            -- 0/1, derived
  manifest_json     TEXT NOT NULL,      -- git commit, model pins, lib versions, config hashes
  attempt_id TEXT NOT NULL UNIQUE,
  retry_of_run_id TEXT REFERENCES run(run_id),
  oracle_k INTEGER CHECK (oracle_k IS NULL OR (oracle_k BETWEEN 1 AND 5 AND arm = 'oracle')),
  replay_session_id TEXT CHECK (replay_session_id IS NULL OR mode = 'replay')
);
INSERT INTO run_v2 SELECT *, 'legacy:' || run_id, NULL, NULL, CASE WHEN mode = 'replay' THEN run_id END FROM run;
DROP TABLE run;
ALTER TABLE run_v2 RENAME TO run;

CREATE INDEX idx_run_job ON run(job_id, arm);
CREATE INDEX idx_run_cell ON run(job_id, task_id, arm, seed, framework, oracle_k, replay_session_id);
CREATE TABLE config_memory_v2 (
  mem_id            TEXT PRIMARY KEY,
  source_run_id     TEXT NOT NULL REFERENCES run(run_id),
  domain            TEXT NOT NULL,
  statement         TEXT NOT NULL,
  embedding         BLOB NOT NULL,      -- 384 float32
  embed_model       TEXT NOT NULL,
  complexity_json   TEXT NOT NULL,
  budget_json       TEXT NOT NULL,
  config_json       TEXT NOT NULL,
  quality           REAL NOT NULL,
  cost_usd          REAL NOT NULL,
  created_at        TEXT NOT NULL,
  task_id TEXT NOT NULL REFERENCES task(task_id)
);
INSERT INTO config_memory_v2 SELECT *, (SELECT task_id FROM run WHERE run_id = config_memory.source_run_id) FROM config_memory;
DROP TABLE config_memory;
ALTER TABLE config_memory_v2 RENAME TO config_memory;

CREATE INDEX idx_memory_domain ON config_memory(domain);
CREATE TABLE replacement_event_v2 (
  event_id          TEXT PRIMARY KEY,
  run_id            TEXT NOT NULL REFERENCES run(run_id) ON DELETE CASCADE,
  step              INTEGER NOT NULL,
  out_agent_id      TEXT NOT NULL REFERENCES agent_instance(agent_id),
  in_agent_id       TEXT REFERENCES agent_instance(agent_id),   -- NULL when denied
  outcome           TEXT NOT NULL CHECK (outcome IN
                      ('executed','pending','cancelled','denied_budget','denied_cap','unsupported_adapter')),
  trigger_dimension TEXT NOT NULL,
  trigger_value     REAL,
  threshold         REAL,
  window_size       INTEGER,
  handoff_tokens    INTEGER,
  handoff_cost_usd  REAL,
  quality_before    REAL,
  quality_after     REAL,   -- windowed means, for H4
  justification     TEXT NOT NULL CHECK (length(trim(justification)) > 0),
  created_at        TEXT NOT NULL,
  template_id TEXT,
  swap_mode TEXT CHECK (swap_mode IN ('immediate','boundary')),
  candidate_agent_id TEXT,
  output_id TEXT REFERENCES agent_output(output_id),
  CHECK (outcome != 'pending' OR (swap_mode IS 'boundary' AND candidate_agent_id IS NOT NULL)),
  CHECK (outcome = 'executed' OR in_agent_id IS NULL)
);
INSERT INTO replacement_event_v2 SELECT *, NULL, NULL, NULL, NULL FROM replacement_event;
DROP TABLE replacement_event;
ALTER TABLE replacement_event_v2 RENAME TO replacement_event;
CREATE TABLE oracle_sweep_v2 (
  task_id           TEXT NOT NULL REFERENCES task(task_id),
  k                 INTEGER NOT NULL CHECK (k BETWEEN 1 AND 5),
  seed              INTEGER NOT NULL,
  quality           REAL NOT NULL,
  cost_usd          REAL NOT NULL,
  tokens            INTEGER,
  wall_ms           INTEGER,
  run_id TEXT UNIQUE REFERENCES run(run_id),
  sweep_id TEXT NOT NULL,
  PRIMARY KEY (sweep_id, task_id, k, seed, run_id)
);
INSERT INTO oracle_sweep_v2 SELECT *, NULL, 'legacy' FROM oracle_sweep;
DROP TABLE oracle_sweep;
ALTER TABLE oracle_sweep_v2 RENAME TO oracle_sweep;

CREATE UNIQUE INDEX idx_oracle_legacy ON oracle_sweep(sweep_id, task_id, k, seed) WHERE run_id IS NULL;
ALTER TABLE agent_instance ADD COLUMN role_slot TEXT;
ALTER TABLE agent_output ADD COLUMN call_id TEXT;
CREATE UNIQUE INDEX idx_output_call ON agent_output(run_id, call_id);
ALTER TABLE budget_event ADD COLUMN call_id TEXT;
ALTER TABLE score ADD COLUMN details_json TEXT CHECK (details_json IS NULL OR layer = 'l3_verifier');
ALTER TABLE judge_validation ADD COLUMN label_type TEXT NOT NULL DEFAULT 'legacy_numeric'
  CHECK (label_type IN ('legacy_numeric','binary','ordinal','continuous'));
ALTER TABLE judge_validation ADD COLUMN labels_json TEXT;
ALTER TABLE injected_failure ADD COLUMN scope_key TEXT;
ALTER TABLE injected_failure ADD COLUMN original_sha256 TEXT;
ALTER TABLE injected_failure ADD COLUMN corrupted_sha256 TEXT;
ALTER TABLE injected_failure ADD COLUMN mutation_detail TEXT;
ALTER TABLE injected_failure ADD COLUMN token_overlap REAL;
CREATE TABLE injection_detection (
  inj_id TEXT NOT NULL REFERENCES injected_failure(inj_id) ON DELETE CASCADE,
  layer TEXT NOT NULL CHECK (layer IN ('l1_embed','l2_judge','l3_verifier')),
  observation TEXT NOT NULL CHECK (observation IN ('detected','missed','unevaluated','inapplicable','failed')),
  step INTEGER,
  PRIMARY KEY (inj_id, layer)
);
INSERT INTO injection_detection
SELECT inj_id, detected_by_layer, CASE detected WHEN 1 THEN 'detected' ELSE 'missed' END, detected_at_step
FROM injected_failure WHERE detected_by_layer IN ('l1_embed','l2_judge','l3_verifier');
