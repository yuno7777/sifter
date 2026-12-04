-- Deterministic enterprise seed data with realistic NULLs, soft deletes,
-- multi-currency orders, discontinued SKUs, partial refunds, and duplicate emails.

-- 1. Warehouses (4 total, 1 inactive)
INSERT INTO warehouses (warehouse_id, code, region, capacity_units, is_active) VALUES
    (1, 'WH-NYC', 'US-EAST', 50000, TRUE),
    (2, 'WH-SFO', 'US-WEST', 38000, TRUE),
    (3, 'WH-FRA', 'EU-CENTRAL', 42000, TRUE),
    (4, 'WH-BLR', 'AP-SOUTH', 25000, FALSE);

SELECT setval('warehouses_warehouse_id_seq', 4);

-- 2. Customers (60 total: includes NULL tiers, soft-deleted rows, and duplicate emails across soft-deleted + active)
INSERT INTO customers (customer_id, email, full_name, tier, region, created_at, deleted_at)
SELECT
    i,
    CASE
        WHEN i IN (51, 52, 53) THEN 'user' || (i - 50) || '@acme.io' -- duplicate email with active users 1,2,3
        ELSE 'user' || i || '@acme.io'
    END AS email,
    'Customer ' || i AS full_name,
    CASE
        WHEN i % 7 = 0 THEN NULL
        WHEN i % 3 = 0 THEN 'enterprise'
        WHEN i % 3 = 1 THEN 'pro'
        ELSE 'free'
    END AS tier,
    (ARRAY['US-EAST', 'US-WEST', 'EU-CENTRAL', 'AP-SOUTH'])[(i % 4) + 1] AS region,
    TIMESTAMPTZ '2025-01-01 09:00:00+00' + (i * INTERVAL '4 days') AS created_at,
    CASE
        WHEN i IN (8, 17, 26, 35, 44, 51, 52, 53) THEN TIMESTAMPTZ '2025-09-15 12:00:00+00' + (i * INTERVAL '1 day')
        ELSE NULL
    END AS deleted_at
FROM generate_series(1, 60) AS i;

SELECT setval('customers_customer_id_seq', 60);

-- 3. Products (36 total: includes NULL cost_cents and discontinued SKUs)
INSERT INTO products (product_id, sku, name, category, unit_price_cents, cost_cents, discontinued_at)
SELECT
    i,
    'SKU-' || LPAD(i::TEXT, 4, '0') AS sku,
    'Product ' || i AS name,
    (ARRAY['hardware', 'software', 'accessories', 'services'])[(i % 4) + 1] AS category,
    (1500 + (i * 425))::BIGINT AS unit_price_cents,
    CASE
        WHEN i % 6 = 0 THEN NULL
        ELSE ((1500 + (i * 425)) * 60 / 100)::BIGINT
    END AS cost_cents,
    CASE
        WHEN i IN (5, 12, 23, 30, 34) THEN TIMESTAMPTZ '2025-08-01 00:00:00+00' + (i * INTERVAL '2 days')
        ELSE NULL
    END AS discontinued_at
FROM generate_series(1, 36) AS i;

SELECT setval('products_product_id_seq', 36);

-- 4. Inventory Snapshots (144 rows: 4 warehouses x 12 products x 3 dates)
INSERT INTO inventory_snapshots (warehouse_id, product_id, quantity_on_hand, reserved_qty, captured_at)
SELECT
    w_id,
    p_id,
    ((w_id * 37 + p_id * 19 + d_idx * 11) % 240) + 10 AS quantity_on_hand,
    ((w_id * 7 + p_id * 5 + d_idx * 3) % 25) AS reserved_qty,
    (ARRAY[
        TIMESTAMPTZ '2025-10-01 00:00:00+00',
        TIMESTAMPTZ '2025-11-01 00:00:00+00',
        TIMESTAMPTZ '2025-12-01 00:00:00+00'
    ])[d_idx] AS captured_at
FROM generate_series(1, 4) AS w_id
CROSS JOIN generate_series(1, 12) AS p_id
CROSS JOIN generate_series(1, 3) AS d_idx;

-- 5. Orders (160 orders across customers 1..54 so customers 55..60 have zero orders;
--    customers 49..50 have only cancelled orders)
INSERT INTO orders (order_id, customer_id, status, currency, discount_cents, shipping_cents, created_at, deleted_at)
SELECT
    i,
    CASE
        WHEN i <= 150 THEN ((i - 1) % 48) + 1
        WHEN i <= 155 THEN 49 + (i % 2) -- customers 49, 50
        ELSE 51 + (i % 3) -- soft-deleted duplicate email customers 51, 52, 53
    END AS customer_id,
    CASE
        WHEN i BETWEEN 151 AND 155 THEN 'cancelled'
        WHEN i % 10 = 0 THEN 'cancelled'
        WHEN i % 10 = 1 THEN 'draft'
        WHEN i % 10 IN (2, 3) THEN 'partially_refunded'
        WHEN i % 10 IN (4, 5, 6) THEN 'shipped'
        ELSE 'confirmed'
    END AS status,
    (ARRAY['USD', 'EUR', 'INR'])[(i % 3) + 1] AS currency,
    CASE
        WHEN i % 4 = 0 THEN NULL
        ELSE ((i % 7) * 250)
    END AS discount_cents,
    CASE
        WHEN i % 5 = 0 THEN NULL
        ELSE 500 + ((i % 4) * 250)
    END AS shipping_cents,
    TIMESTAMPTZ '2025-06-01 10:00:00+00' + (i * INTERVAL '28 hours') AS created_at,
    CASE
        WHEN i IN (13, 39, 65, 91, 117, 143) THEN TIMESTAMPTZ '2025-11-20 15:00:00+00'
        ELSE NULL
    END AS deleted_at
FROM generate_series(1, 160) AS i;

SELECT setval('orders_order_id_seq', 160);

-- 6. Order Items (380 items: 2-3 items per order, with NULL warehouse_id and NULL tax_bps)
INSERT INTO order_items (order_id, product_id, warehouse_id, quantity, unit_price_cents, tax_bps)
SELECT
    o_id,
    ((o_id * 3 + item_idx * 5) % 36) + 1 AS product_id,
    CASE
        WHEN (o_id + item_idx) % 9 = 0 THEN NULL
        ELSE ((o_id + item_idx) % 4) + 1
    END AS warehouse_id,
    ((o_id + item_idx) % 5) + 1 AS quantity,
    (1500 + ((((o_id * 3 + item_idx * 5) % 36) + 1) * 425))::BIGINT AS unit_price_cents,
    CASE
        WHEN (o_id + item_idx) % 5 = 0 THEN NULL
        ELSE (ARRAY[500, 825, 1200, 1800])[((o_id + item_idx) % 4) + 1]
    END AS tax_bps
FROM generate_series(1, 160) AS o_id
CROSS JOIN generate_series(1, 3) AS item_idx
WHERE NOT (o_id % 3 = 0 AND item_idx = 3);

-- 7. Invoices (140 invoices for orders 1..140; includes open, paid, void, overdue)
INSERT INTO invoices (order_id, issued_at, due_at, paid_at, amount_due_cents, status)
SELECT
    o.order_id,
    o.created_at + INTERVAL '2 hours' AS issued_at,
    o.created_at + INTERVAL '30 days' AS due_at,
    CASE
        WHEN o.order_id % 6 IN (0, 1, 2) THEN o.created_at + INTERVAL '5 days'
        ELSE NULL
    END AS paid_at,
    GREATEST(
        1000,
        (
            SELECT COALESCE(SUM(oi.quantity * oi.unit_price_cents), 0)
            FROM order_items oi
            WHERE oi.order_id = o.order_id
        ) - COALESCE(o.discount_cents, 0) + COALESCE(o.shipping_cents, 0)
    ) AS amount_due_cents,
    CASE
        WHEN o.status = 'cancelled' OR o.deleted_at IS NOT NULL THEN 'void'
        WHEN o.order_id % 6 IN (0, 1, 2) THEN 'paid'
        WHEN o.order_id % 6 = 3 THEN 'overdue'
        ELSE 'open'
    END AS status
FROM orders o
WHERE o.order_id <= 140;

-- 8. Refunds (48 refunds: order-level NULL order_item_id + item-level, some unprocessed NULL processed_at)
INSERT INTO refunds (order_id, order_item_id, refund_cents, reason, processed_at)
SELECT
    o.order_id,
    CASE
        WHEN o.order_id % 3 = 0 THEN NULL
        ELSE (SELECT MIN(oi.order_item_id) FROM order_items oi WHERE oi.order_id = o.order_id)
    END AS order_item_id,
    CASE
        WHEN o.status = 'cancelled' THEN 3500
        ELSE 1200 + ((o.order_id % 5) * 400)
    END AS refund_cents,
    (ARRAY['damaged_item', 'late_delivery', 'duplicate_charge', 'customer_request'])[(o.order_id % 4) + 1] AS reason,
    CASE
        WHEN o.order_id % 4 = 0 THEN NULL
        ELSE o.created_at + INTERVAL '7 days'
    END AS processed_at
FROM orders o
WHERE o.status IN ('partially_refunded', 'cancelled')
   OR o.order_id IN (4, 14, 24, 34, 44, 54, 64, 74)
LIMIT 48;

GRANT SELECT ON ALL TABLES IN SCHEMA public TO sifter_readonly;
