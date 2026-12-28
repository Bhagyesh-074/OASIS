-- Retain historical outcomes and all links while distinguishing new template exhaustion.
CREATE TABLE replacement_event_v5 (
  event_id          TEXT PRIMARY KEY,
  run_id            TEXT NOT NULL REFERENCES run(run_id) ON DELETE CASCADE,
  step              INTEGER NOT NULL,
  out_agent_id      TEXT NOT NULL REFERENCES agent_instance(agent_id),
  in_agent_id       TEXT REFERENCES agent_instance(agent_id),   -- NULL when denied
  outcome           TEXT NOT NULL CHECK (outcome IN
                      ('executed','pending','cancelled','denied_budget','denied_cap','denied_exhausted','unsupported_adapter')),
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
INSERT INTO replacement_event_v5 SELECT * FROM replacement_event;
DROP TABLE replacement_event;
ALTER TABLE replacement_event_v5 RENAME TO replacement_event;
