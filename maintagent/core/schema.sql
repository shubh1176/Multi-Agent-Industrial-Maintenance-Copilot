PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    username TEXT UNIQUE NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('technician','supervisor','stores','admin')),
    clearance INTEGER NOT NULL DEFAULT 0,
    skills TEXT NOT NULL DEFAULT '[]',
    hours_per_day REAL NOT NULL DEFAULT 6,
    token_hash TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS equipment_model (
    id INTEGER PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    category TEXT NOT NULL DEFAULT 'general',
    maker TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS manual (
    id INTEGER PRIMARY KEY,
    model_id INTEGER NOT NULL REFERENCES equipment_model(id),
    title TEXT NOT NULL,
    filename TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    revision TEXT,
    classification INTEGER NOT NULL DEFAULT 0,
    distribution TEXT,
    status TEXT NOT NULL DEFAULT 'processing'
        CHECK (status IN ('processing','review','active','superseded','failed')),
    pages INTEGER,
    superseded_by INTEGER REFERENCES manual(id),
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS ingest_job (
    id INTEGER PRIMARY KEY,
    manual_id INTEGER NOT NULL REFERENCES manual(id),
    status TEXT NOT NULL DEFAULT 'queued',
    stage TEXT,
    progress REAL NOT NULL DEFAULT 0,
    message TEXT,
    stats TEXT,
    started_at TEXT,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS page (
    id INTEGER PRIMARY KEY,
    manual_id INTEGER NOT NULL REFERENCES manual(id) ON DELETE CASCADE,
    page_no INTEGER NOT NULL,
    label TEXT,
    kind TEXT NOT NULL DEFAULT 'other',
    text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_page_manual ON page(manual_id, page_no);

CREATE TABLE IF NOT EXISTS chunk (
    id INTEGER PRIMARY KEY,
    manual_id INTEGER NOT NULL REFERENCES manual(id) ON DELETE CASCADE,
    page_no INTEGER NOT NULL,
    kind TEXT NOT NULL DEFAULT 'other',
    text TEXT NOT NULL,
    injection_flag INTEGER NOT NULL DEFAULT 0,
    embedding BLOB
);
CREATE INDEX IF NOT EXISTS idx_chunk_manual ON chunk(manual_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(text, content='chunk', content_rowid='id');

CREATE TABLE IF NOT EXISTS fault_entry (
    id INTEGER PRIMARY KEY,
    manual_id INTEGER NOT NULL REFERENCES manual(id) ON DELETE CASCADE,
    symptom TEXT NOT NULL,
    page_start INTEGER NOT NULL,
    page_end INTEGER NOT NULL,
    confidence REAL NOT NULL DEFAULT 0.5,
    source TEXT NOT NULL DEFAULT 'rule',
    status TEXT NOT NULL DEFAULT 'ok' CHECK (status IN ('ok','needs_review','rejected')),
    embedding BLOB
);

CREATE TABLE IF NOT EXISTS fault_check (
    id INTEGER PRIMARY KEY,
    fault_id INTEGER NOT NULL REFERENCES fault_entry(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    check_text TEXT NOT NULL,
    corrective_action TEXT,
    page INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS part (
    id INTEGER PRIMARY KEY,
    manual_id INTEGER NOT NULL REFERENCES manual(id) ON DELETE CASCADE,
    nsn TEXT,
    part_number TEXT,
    name TEXT NOT NULL,
    page INTEGER NOT NULL,
    confidence REAL NOT NULL DEFAULT 0.7
);
CREATE INDEX IF NOT EXISTS idx_part_nsn ON part(nsn);
CREATE INDEX IF NOT EXISTS idx_part_pn ON part(part_number);

CREATE TABLE IF NOT EXISTS spec (
    id INTEGER PRIMARY KEY,
    manual_id INTEGER NOT NULL REFERENCES manual(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    value TEXT NOT NULL,
    unit TEXT NOT NULL,
    page INTEGER NOT NULL,
    context TEXT,
    confidence REAL NOT NULL DEFAULT 0.7
);

CREATE TABLE IF NOT EXISTS warning (
    id INTEGER PRIMARY KEY,
    manual_id INTEGER NOT NULL REFERENCES manual(id) ON DELETE CASCADE,
    page INTEGER NOT NULL,
    level TEXT NOT NULL,
    text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_warning_page ON warning(manual_id, page);

CREATE TABLE IF NOT EXISTS service_interval (
    id INTEGER PRIMARY KEY,
    manual_id INTEGER NOT NULL REFERENCES manual(id) ON DELETE CASCADE,
    task TEXT NOT NULL,
    interval_value REAL NOT NULL,
    interval_unit TEXT NOT NULL,
    page INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS review_question (
    id INTEGER PRIMARY KEY,
    manual_id INTEGER NOT NULL REFERENCES manual(id) ON DELETE CASCADE,
    item_type TEXT NOT NULL,
    item_id INTEGER,
    page INTEGER,
    question TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open','answered','dismissed')),
    answer TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS asset (
    id INTEGER PRIMARY KEY,
    model_id INTEGER NOT NULL REFERENCES equipment_model(id),
    tag TEXT UNIQUE NOT NULL,
    serial TEXT,
    status TEXT NOT NULL DEFAULT 'ready' CHECK (status IN ('ready','down','maintenance')),
    usage_hours REAL NOT NULL DEFAULT 0,
    usage_km REAL NOT NULL DEFAULT 0,
    location TEXT,
    last_service_hours REAL NOT NULL DEFAULT 0,
    last_service_at TEXT
);

CREATE TABLE IF NOT EXISTS inventory_item (
    id INTEGER PRIMARY KEY,
    part_number TEXT,
    nsn TEXT,
    name TEXT NOT NULL,
    qty INTEGER NOT NULL DEFAULT 0,
    min_qty INTEGER NOT NULL DEFAULT 1,
    location TEXT,
    lead_time_days INTEGER NOT NULL DEFAULT 14
);

CREATE TABLE IF NOT EXISTS work_order (
    id INTEGER PRIMARY KEY,
    asset_id INTEGER NOT NULL REFERENCES asset(id),
    title TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'repair' CHECK (kind IN ('repair','service','controlled_exchange')),
    fault_text TEXT,
    diagnosis TEXT,
    steps TEXT NOT NULL DEFAULT '[]',
    parts TEXT NOT NULL DEFAULT '[]',
    est_hours REAL NOT NULL DEFAULT 2,
    priority INTEGER NOT NULL DEFAULT 2,
    skill TEXT,
    status TEXT NOT NULL DEFAULT 'draft'
        CHECK (status IN ('draft','approved','rejected','in_progress','closed')),
    created_by INTEGER REFERENCES users(id),
    approved_by INTEGER REFERENCES users(id),
    assignee_id INTEGER REFERENCES users(id),
    root_cause TEXT,
    session_id INTEGER,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    closed_at TEXT
);

CREATE TABLE IF NOT EXISTS fault_event (
    id INTEGER PRIMARY KEY,
    asset_id INTEGER NOT NULL REFERENCES asset(id),
    occurred_at TEXT NOT NULL,
    usage_hours REAL,
    usage_km REAL,
    symptom TEXT NOT NULL,
    root_cause TEXT,
    attributes TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS case_memory (
    id INTEGER PRIMARY KEY,
    model_id INTEGER NOT NULL REFERENCES equipment_model(id),
    symptom TEXT NOT NULL,
    root_cause TEXT NOT NULL,
    fix TEXT,
    outcome TEXT NOT NULL DEFAULT 'fixed',
    work_order_id INTEGER,
    embedding BLOB,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS chat_session (
    id INTEGER PRIMARY KEY,
    user_id INTEGER REFERENCES users(id),
    asset_id INTEGER REFERENCES asset(id),
    state TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS chat_message (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES chat_session(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    meta TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS reorder (
    id INTEGER PRIMARY KEY,
    inventory_item_id INTEGER NOT NULL REFERENCES inventory_item(id),
    qty INTEGER NOT NULL,
    reason TEXT,
    status TEXT NOT NULL DEFAULT 'draft' CHECK (status IN ('draft','approved','rejected')),
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS kg_edge (
    id INTEGER PRIMARY KEY,
    src TEXT NOT NULL,
    dst TEXT NOT NULL,
    rel TEXT NOT NULL,
    manual_id INTEGER,
    page INTEGER
);
CREATE INDEX IF NOT EXISTS idx_kg_src ON kg_edge(src);
CREATE INDEX IF NOT EXISTS idx_kg_dst ON kg_edge(dst);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY,
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    target TEXT,
    details TEXT NOT NULL DEFAULT '{}',
    prev_hash TEXT NOT NULL,
    hash TEXT NOT NULL
);
