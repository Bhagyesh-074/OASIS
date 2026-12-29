-- The ledger survives a crash between dispatch and final run accounting.
CREATE TABLE spend_reservation (
  call_id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL REFERENCES run(run_id),
  retry_of_call_id TEXT REFERENCES spend_reservation(call_id),
  purpose TEXT NOT NULL CHECK (purpose IN ('productive','supervision')),
  reserved_nusd INTEGER NOT NULL CHECK (reserved_nusd >= 0),
  actual_nusd INTEGER CHECK (actual_nusd >= 0),
  status TEXT NOT NULL CHECK (status IN ('reserved','dispatching','settled','released','uncertain','cancelled')),
  created_at TEXT NOT NULL,
  resolved_at TEXT,
  CHECK ((status = 'settled') = (actual_nusd IS NOT NULL)),
  CHECK ((status IN ('reserved','dispatching')) = (resolved_at IS NULL))
);
CREATE INDEX idx_spend_reservation_run ON spend_reservation(run_id);

-- The first admitted call fixes an upper bound for all workers using this database.
CREATE TABLE spend_limit (
  singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
  ceiling_nusd INTEGER NOT NULL CHECK (ceiling_nusd > 0)
);
