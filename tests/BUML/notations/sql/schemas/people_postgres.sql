-- Joined-table inheritance: the subclasses have the key of the parent
CREATE TABLE person (
    id SERIAL PRIMARY KEY,
    name VARCHAR(100) NOT NULL,
    born DATE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE employee (
    id INTEGER PRIMARY KEY REFERENCES person (id) ON DELETE CASCADE,
    "from" DATE NOT NULL DEFAULT '2020-01-31',
    contract_hours SMALLINT CHECK (contract_hours BETWEEN 1 AND 40),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE manager (
    id INTEGER PRIMARY KEY REFERENCES employee (id),
    budget DOUBLE PRECISION
);
-- One to one: a key of its own name
CREATE TABLE badge (
    employee_id INTEGER PRIMARY KEY REFERENCES employee (id),
    code CHAR(8) NOT NULL UNIQUE
);
CREATE TABLE department (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    head_id INTEGER UNIQUE REFERENCES manager (id),
    parent_department INTEGER REFERENCES department (id)
);
ALTER TABLE employee ADD COLUMN department_id INTEGER REFERENCES department (id);
