-- Sifter Messy Enterprise PostgreSQL Schema (8 interconnected tables)

CREATE TABLE customers (
    customer_id SERIAL PRIMARY KEY,
    email TEXT NOT NULL,
    full_name TEXT NOT NULL,
    tier TEXT CHECK (tier IN ('free', 'pro', 'enterprise')),
    region TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    deleted_at TIMESTAMPTZ NULL
);

CREATE TABLE warehouses (
    warehouse_id SERIAL PRIMARY KEY,
    code TEXT NOT NULL UNIQUE,
    region TEXT NOT NULL,
    capacity_units INT NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE products (
    product_id SERIAL PRIMARY KEY,
    sku TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    unit_price_cents BIGINT NOT NULL,
    cost_cents BIGINT NULL,
    discontinued_at TIMESTAMPTZ NULL
);

CREATE TABLE inventory_snapshots (
    snapshot_id SERIAL PRIMARY KEY,
    warehouse_id INT NOT NULL REFERENCES warehouses(warehouse_id),
    product_id INT NOT NULL REFERENCES products(product_id),
    quantity_on_hand INT NOT NULL,
    reserved_qty INT NOT NULL DEFAULT 0,
    captured_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE orders (
    order_id SERIAL PRIMARY KEY,
    customer_id INT NOT NULL REFERENCES customers(customer_id),
    status TEXT NOT NULL CHECK (status IN ('draft', 'confirmed', 'shipped', 'cancelled', 'partially_refunded')),
    currency TEXT NOT NULL CHECK (currency IN ('USD', 'EUR', 'INR')),
    discount_cents INT NULL,
    shipping_cents INT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    deleted_at TIMESTAMPTZ NULL
);

CREATE TABLE order_items (
    order_item_id SERIAL PRIMARY KEY,
    order_id INT NOT NULL REFERENCES orders(order_id),
    product_id INT NOT NULL REFERENCES products(product_id),
    warehouse_id INT NULL REFERENCES warehouses(warehouse_id),
    quantity INT NOT NULL,
    unit_price_cents BIGINT NOT NULL,
    tax_bps INT NULL
);

CREATE TABLE invoices (
    invoice_id SERIAL PRIMARY KEY,
    order_id INT NOT NULL REFERENCES orders(order_id),
    issued_at TIMESTAMPTZ NOT NULL,
    due_at TIMESTAMPTZ NOT NULL,
    paid_at TIMESTAMPTZ NULL,
    amount_due_cents BIGINT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('open', 'paid', 'void', 'overdue'))
);

CREATE TABLE refunds (
    refund_id SERIAL PRIMARY KEY,
    order_id INT NOT NULL REFERENCES orders(order_id),
    order_item_id INT NULL REFERENCES order_items(order_item_id),
    refund_cents BIGINT NOT NULL,
    reason TEXT NOT NULL,
    processed_at TIMESTAMPTZ NULL
);

CREATE INDEX idx_customers_region ON customers(region);
CREATE INDEX idx_customers_deleted ON customers(deleted_at);
CREATE INDEX idx_orders_customer ON orders(customer_id);
CREATE INDEX idx_orders_status ON orders(status);
CREATE INDEX idx_order_items_order ON order_items(order_id);
CREATE INDEX idx_invoices_order ON invoices(order_id);
CREATE INDEX idx_refunds_order ON refunds(order_id);
CREATE INDEX idx_inventory_wh_prod_time ON inventory_snapshots(warehouse_id, product_id, captured_at);

GRANT USAGE ON SCHEMA public TO sifter_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO sifter_readonly;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO sifter_readonly;
