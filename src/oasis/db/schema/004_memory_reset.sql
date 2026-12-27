-- Keep historical team_config.memory_mem_id references valid across cold starts.
ALTER TABLE config_memory ADD COLUMN retired INTEGER NOT NULL DEFAULT 0 CHECK (retired IN (0, 1));
