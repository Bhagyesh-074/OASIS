-- Preserve audit records even during cascades and INSERT OR REPLACE.
CREATE TRIGGER decision_no_update BEFORE UPDATE ON decision_log
BEGIN
  SELECT RAISE(ABORT, 'decision_log is append-only');
END;

CREATE TRIGGER decision_no_delete BEFORE DELETE ON decision_log
BEGIN
  SELECT RAISE(ABORT, 'decision_log is append-only');
END;

CREATE TRIGGER decision_no_replace BEFORE INSERT ON decision_log
WHEN EXISTS (SELECT 1 FROM decision_log WHERE decision_id = NEW.decision_id)
BEGIN
  SELECT RAISE(ABORT, 'duplicate decision_id');
END;

CREATE TRIGGER output_agent_scope BEFORE INSERT ON agent_output
WHEN NOT EXISTS (
  SELECT 1 FROM agent_instance WHERE agent_id = NEW.agent_id AND run_id = NEW.run_id
)
BEGIN
  SELECT RAISE(ABORT, 'output agent belongs to another run or is missing');
END;

CREATE TRIGGER injection_scope BEFORE INSERT ON injected_failure
WHEN NOT EXISTS (
  SELECT 1 FROM agent_instance WHERE agent_id = NEW.agent_id AND run_id = NEW.run_id
) OR (NEW.output_id IS NOT NULL AND NOT EXISTS (
  SELECT 1 FROM agent_output
  WHERE output_id = NEW.output_id AND run_id = NEW.run_id AND agent_id = NEW.agent_id
))
BEGIN
  SELECT RAISE(ABORT, 'injection must reference its own run and agent');
END;

CREATE TRIGGER successor_scope BEFORE INSERT ON agent_instance
WHEN NEW.replaces_agent_id IS NOT NULL AND NOT EXISTS (
  SELECT 1 FROM agent_instance WHERE agent_id = NEW.replaces_agent_id AND run_id = NEW.run_id
)
BEGIN
  SELECT RAISE(ABORT, 'predecessor must belong to the same run');
END;
