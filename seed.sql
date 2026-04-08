-- =====================
-- TABLE: tasks
-- =====================
CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    difficulty TEXT,
    objective TEXT,
    material_type TEXT,
    required_quantity INT,
    budget FLOAT,
    deadline_days INT,
    quality_threshold FLOAT,
    urgency TEXT,
    max_steps INT,
    negotiation_difficulty FLOAT
);

-- =====================
-- TABLE: suppliers
-- =====================
CREATE TABLE IF NOT EXISTS suppliers (
    supplier_id TEXT PRIMARY KEY,
    price FLOAT,
    quality FLOAT,
    credibility FLOAT,
    delivery INT
);

-- =====================
-- INSERT TASKS
-- =====================
INSERT INTO tasks VALUES
('task_easy','easy','Choose the cheapest valid supplier while meeting quality threshold.','Semiconductor wafer lot',500,28500,18,0.78,'medium',8,0.25),

('task_medium','medium','Balance cost and delivery speed under a strict deadline.','PCB substrate sheets',650,41000,9,0.80,'high',10,0.45),

('task_hard','hard','Split orders across suppliers to optimize cost, reliability, delivery, and payment flexibility.','Battery management IC set',900,59000,10,0.82,'high',12,0.65);

-- =====================
-- INSERT SUPPLIERS
-- =====================
INSERT INTO suppliers VALUES
('Supplier_A',52,0.86,0.90,5),
('Supplier_B',47,0.79,0.84,7),
('Supplier_C',55,0.91,0.95,4),
('Supplier_D',49,0.83,0.88,6),
('Supplier_E',58,0.93,0.97,3);