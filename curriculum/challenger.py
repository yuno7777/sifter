"""Grounded Challenger task generator and adaptive failure-driven Tier 4 synthesizer."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from curriculum.schemas import (
    TaskSpec,
    TierName,
    compute_template_fingerprint,
    extract_required_tables,
)
from curriculum.splits import assert_zero_leakage, assign_zero_leakage_splits
from sandbox.oracle import OracleSandbox
from sifter_core.config import CurriculumConfig, SandboxConfig


def _introspect_schema_stats(oracle: OracleSandbox) -> dict[str, Any]:
    """Introspect live PostgreSQL schema metadata, enum values, and NULL ratios."""
    tables = oracle.list_tables()
    regions = [
        str(r[0])
        for r in oracle.execute_readonly(
            "SELECT DISTINCT region FROM customers ORDER BY region;"
        ).rows
    ]
    categories = [
        str(r[0])
        for r in oracle.execute_readonly(
            "SELECT DISTINCT category FROM products ORDER BY category;"
        ).rows
    ]
    currencies = [
        str(r[0])
        for r in oracle.execute_readonly(
            "SELECT DISTINCT currency FROM orders ORDER BY currency;"
        ).rows
    ]
    return {
        "tables": tables,
        "regions": regions,
        "categories": categories,
        "currencies": currencies,
    }


def _candidate_task_bank() -> list[tuple[TierName, str, str, bool]]:
    """80 distinct enterprise analytics SQL tasks across 4 difficulty tiers (20 per tier).

    Each tuple is ``(tier, prompt, reference_sql, order_sensitive)``.
    Every task uses a distinct SQL structure so zero-leakage splitting separates templates cleanly.
    """
    return [
        # ---------------- TIER 1: Basic Filtering, NULLs & COALESCE (20 tasks) ----------------
        (
            "tier_1_basic_nulls",
            "Count how many active (non-deleted) customers exist in the customers table.",
            "SELECT COUNT(*) AS active_customers FROM customers WHERE deleted_at IS NULL;",
            False,
        ),
        (
            "tier_1_basic_nulls",
            "Count active customers whose subscription tier is NULL.",
            "SELECT COUNT(*) AS null_tier_customers FROM customers "
            "WHERE deleted_at IS NULL AND tier IS NULL;",
            False,
        ),
        (
            "tier_1_basic_nulls",
            "Return the number of active customers per tier, treating NULL tier as 'unknown'.",
            "SELECT COALESCE(tier, 'unknown') AS tier_label, COUNT(*) AS cnt "
            "FROM customers WHERE deleted_at IS NULL GROUP BY COALESCE(tier, 'unknown');",
            False,
        ),
        (
            "tier_1_basic_nulls",
            "Calculate the total discount_cents across all non-deleted orders, treating NULL discounts as 0.",
            "SELECT SUM(COALESCE(discount_cents, 0)) AS total_discount_cents "
            "FROM orders WHERE deleted_at IS NULL;",
            False,
        ),
        (
            "tier_1_basic_nulls",
            "Find the average shipping_cents for confirmed orders (non-deleted), treating NULL shipping as 0.",
            "SELECT AVG(COALESCE(shipping_cents, 0)) AS avg_shipping_cents "
            "FROM orders WHERE deleted_at IS NULL AND status = 'confirmed';",
            False,
        ),
        (
            "tier_1_basic_nulls",
            "List the SKU and name of all currently active (non-discontinued) products in the 'hardware' category ordered by unit_price_cents descending.",
            "SELECT sku, name FROM products "
            "WHERE discontinued_at IS NULL AND category = 'hardware' "
            "ORDER BY unit_price_cents DESC;",
            True,
        ),
        (
            "tier_1_basic_nulls",
            "Count how many products have a NULL cost_cents value.",
            "SELECT COUNT(*) AS missing_cost_products FROM products WHERE cost_cents IS NULL;",
            False,
        ),
        (
            "tier_1_basic_nulls",
            "For each product category, compute the count of active (non-discontinued) products and their maximum unit_price_cents.",
            "SELECT category, COUNT(*) AS active_count, MAX(unit_price_cents) AS max_price "
            "FROM products WHERE discontinued_at IS NULL GROUP BY category;",
            False,
        ),
        (
            "tier_1_basic_nulls",
            "Return the total capacity_units across all active warehouses.",
            "SELECT SUM(capacity_units) AS total_active_capacity "
            "FROM warehouses WHERE is_active = TRUE;",
            False,
        ),
        (
            "tier_1_basic_nulls",
            "List warehouse codes and regions for inactive warehouses.",
            "SELECT code, region FROM warehouses WHERE is_active = FALSE;",
            False,
        ),
        (
            "tier_1_basic_nulls",
            "Count non-deleted orders created on or after 2025-09-01 UTC.",
            "SELECT COUNT(*) AS recent_orders FROM orders "
            "WHERE deleted_at IS NULL AND created_at >= TIMESTAMPTZ '2025-09-01 00:00:00+00';",
            False,
        ),
        (
            "tier_1_basic_nulls",
            "Count non-deleted orders grouped by status.",
            "SELECT status, COUNT(*) AS order_count FROM orders "
            "WHERE deleted_at IS NULL GROUP BY status;",
            False,
        ),
        (
            "tier_1_basic_nulls",
            "Sum amount_due_cents for all paid invoices.",
            "SELECT SUM(amount_due_cents) AS total_paid_cents "
            "FROM invoices WHERE status = 'paid';",
            False,
        ),
        (
            "tier_1_basic_nulls",
            "Count invoices that are either 'open' or 'overdue' and have a NULL paid_at timestamp.",
            "SELECT COUNT(*) AS unpaid_invoices FROM invoices "
            "WHERE status IN ('open', 'overdue') AND paid_at IS NULL;",
            False,
        ),
        (
            "tier_1_basic_nulls",
            "Compute the total refund_cents for processed refunds (processed_at IS NOT NULL).",
            "SELECT SUM(refund_cents) AS processed_refund_cents "
            "FROM refunds WHERE processed_at IS NOT NULL;",
            False,
        ),
        (
            "tier_1_basic_nulls",
            "Count pending refunds where processed_at IS NULL, grouped by reason.",
            "SELECT reason, COUNT(*) AS pending_count FROM refunds "
            "WHERE processed_at IS NULL GROUP BY reason;",
            False,
        ),
        (
            "tier_1_basic_nulls",
            "Find the minimum and maximum unit_price_cents among discontinued products.",
            "SELECT MIN(unit_price_cents) AS min_price, MAX(unit_price_cents) AS max_price "
            "FROM products WHERE discontinued_at IS NOT NULL;",
            False,
        ),
        (
            "tier_1_basic_nulls",
            "Return the top 5 most expensive active products (sku and unit_price_cents), ordered by unit_price_cents DESC then sku ASC.",
            "SELECT sku, unit_price_cents FROM products "
            "WHERE discontinued_at IS NULL "
            "ORDER BY unit_price_cents DESC, sku ASC LIMIT 5;",
            True,
        ),
        (
            "tier_1_basic_nulls",
            "Count order_items where tax_bps IS NULL.",
            "SELECT COUNT(*) AS untaxed_items FROM order_items WHERE tax_bps IS NULL;",
            False,
        ),
        (
            "tier_1_basic_nulls",
            "Compute total available inventory (quantity_on_hand - reserved_qty) captured on 2025-12-01 UTC.",
            "SELECT SUM(quantity_on_hand - reserved_qty) AS total_available "
            "FROM inventory_snapshots WHERE captured_at = TIMESTAMPTZ '2025-12-01 00:00:00+00';",
            False,
        ),
        # ---------------- TIER 2: Multi-Table JOINs & Soft Deletes (20 tasks) ----------------
        (
            "tier_2_joins_soft_delete",
            "Count non-deleted orders placed by active (non-deleted) customers in each customer region.",
            "SELECT c.region, COUNT(o.order_id) AS order_count "
            "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
            "WHERE c.deleted_at IS NULL AND o.deleted_at IS NULL GROUP BY c.region;",
            False,
        ),
        (
            "tier_2_joins_soft_delete",
            "Calculate gross line-item revenue (SUM(oi.quantity * oi.unit_price_cents)) per product category across non-deleted, non-cancelled orders.",
            "SELECT p.category, SUM(oi.quantity * oi.unit_price_cents) AS gross_revenue_cents "
            "FROM order_items oi "
            "JOIN orders o ON oi.order_id = o.order_id "
            "JOIN products p ON oi.product_id = p.product_id "
            "WHERE o.deleted_at IS NULL AND o.status <> 'cancelled' "
            "GROUP BY p.category;",
            False,
        ),
        (
            "tier_2_joins_soft_delete",
            "Find total paid invoice amount_due_cents per customer tier (coalescing NULL tier to 'unknown') for active customers and non-deleted orders.",
            "SELECT COALESCE(c.tier, 'unknown') AS tier_label, SUM(i.amount_due_cents) AS paid_cents "
            "FROM invoices i "
            "JOIN orders o ON i.order_id = o.order_id "
            "JOIN customers c ON o.customer_id = c.customer_id "
            "WHERE i.status = 'paid' AND o.deleted_at IS NULL AND c.deleted_at IS NULL "
            "GROUP BY COALESCE(c.tier, 'unknown');",
            False,
        ),
        (
            "tier_2_joins_soft_delete",
            "List active warehouses (code) and their total fulfilled item quantity from order_items on shipped, non-deleted orders.",
            "SELECT w.code, SUM(oi.quantity) AS shipped_units "
            "FROM warehouses w "
            "JOIN order_items oi ON w.warehouse_id = oi.warehouse_id "
            "JOIN orders o ON oi.order_id = o.order_id "
            "WHERE w.is_active = TRUE AND o.deleted_at IS NULL AND o.status = 'shipped' "
            "GROUP BY w.code;",
            False,
        ),
        (
            "tier_2_joins_soft_delete",
            "Count distinct active customers who have at least one paid invoice on a non-deleted order.",
            "SELECT COUNT(DISTINCT c.customer_id) AS paying_customers "
            "FROM customers c "
            "JOIN orders o ON c.customer_id = o.customer_id "
            "JOIN invoices i ON o.order_id = i.order_id "
            "WHERE c.deleted_at IS NULL AND o.deleted_at IS NULL AND i.status = 'paid';",
            False,
        ),
        (
            "tier_2_joins_soft_delete",
            "For each refund reason, compute total processed refund_cents on non-deleted orders.",
            "SELECT r.reason, SUM(r.refund_cents) AS total_refund_cents "
            "FROM refunds r JOIN orders o ON r.order_id = o.order_id "
            "WHERE r.processed_at IS NOT NULL AND o.deleted_at IS NULL "
            "GROUP BY r.reason;",
            False,
        ),
        (
            "tier_2_joins_soft_delete",
            "Find the total quantity sold for discontinued products across non-deleted, non-cancelled orders.",
            "SELECT COALESCE(SUM(oi.quantity), 0) AS discontinued_units_sold "
            "FROM order_items oi "
            "JOIN products p ON oi.product_id = p.product_id "
            "JOIN orders o ON oi.order_id = o.order_id "
            "WHERE p.discontinued_at IS NOT NULL AND o.deleted_at IS NULL AND o.status <> 'cancelled';",
            False,
        ),
        (
            "tier_2_joins_soft_delete",
            "Count how many non-deleted orders do NOT have an invoice row yet.",
            "SELECT COUNT(*) AS uninvoiced_orders "
            "FROM orders o LEFT JOIN invoices i ON o.order_id = i.order_id "
            "WHERE o.deleted_at IS NULL AND i.invoice_id IS NULL;",
            False,
        ),
        (
            "tier_2_joins_soft_delete",
            "List customer_id and full_name of active customers who have never placed any order, ordered by customer_id ASC.",
            "SELECT c.customer_id, c.full_name "
            "FROM customers c LEFT JOIN orders o ON c.customer_id = o.customer_id "
            "WHERE c.deleted_at IS NULL AND o.order_id IS NULL "
            "ORDER BY c.customer_id ASC;",
            True,
        ),
        (
            "tier_2_joins_soft_delete",
            "Sum overdue invoice amount_due_cents per customer region for active customers and non-deleted orders.",
            "SELECT c.region, SUM(i.amount_due_cents) AS overdue_cents "
            "FROM invoices i "
            "JOIN orders o ON i.order_id = o.order_id "
            "JOIN customers c ON o.customer_id = c.customer_id "
            "WHERE i.status = 'overdue' AND o.deleted_at IS NULL AND c.deleted_at IS NULL "
            "GROUP BY c.region;",
            False,
        ),
        (
            "tier_2_joins_soft_delete",
            "Compute total estimated gross margin (SUM(oi.quantity * (oi.unit_price_cents - p.cost_cents))) for products with non-NULL cost_cents on shipped, non-deleted orders.",
            "SELECT SUM(oi.quantity * (oi.unit_price_cents - p.cost_cents)) AS gross_margin_cents "
            "FROM order_items oi "
            "JOIN products p ON oi.product_id = p.product_id "
            "JOIN orders o ON oi.order_id = o.order_id "
            "WHERE p.cost_cents IS NOT NULL AND o.deleted_at IS NULL AND o.status = 'shipped';",
            False,
        ),
        (
            "tier_2_joins_soft_delete",
            "Count void invoices that belong to soft-deleted orders.",
            "SELECT COUNT(*) AS void_deleted_invoices "
            "FROM invoices i JOIN orders o ON i.order_id = o.order_id "
            "WHERE i.status = 'void' AND o.deleted_at IS NOT NULL;",
            False,
        ),
        (
            "tier_2_joins_soft_delete",
            "For each active warehouse code, return total quantity_on_hand on 2025-12-01 UTC.",
            "SELECT w.code, SUM(s.quantity_on_hand) AS on_hand "
            "FROM warehouses w JOIN inventory_snapshots s ON w.warehouse_id = s.warehouse_id "
            "WHERE w.is_active = TRUE AND s.captured_at = TIMESTAMPTZ '2025-12-01 00:00:00+00' "
            "GROUP BY w.code;",
            False,
        ),
        (
            "tier_2_joins_soft_delete",
            "Find the top 5 active customers (customer_id, order_count) by number of non-deleted, non-cancelled orders, ordered by order_count DESC, customer_id ASC.",
            "SELECT c.customer_id, COUNT(o.order_id) AS order_count "
            "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
            "WHERE c.deleted_at IS NULL AND o.deleted_at IS NULL AND o.status <> 'cancelled' "
            "GROUP BY c.customer_id ORDER BY order_count DESC, c.customer_id ASC LIMIT 5;",
            True,
        ),
        (
            "tier_2_joins_soft_delete",
            "Calculate average order item count per non-deleted order for each order status.",
            "SELECT status, AVG(item_cnt) AS avg_items FROM ("
            "SELECT o.order_id, o.status, COUNT(oi.order_item_id) AS item_cnt "
            "FROM orders o JOIN order_items oi ON o.order_id = oi.order_id "
            "WHERE o.deleted_at IS NULL GROUP BY o.order_id, o.status"
            ") sub GROUP BY status;",
            False,
        ),
        (
            "tier_2_joins_soft_delete",
            "Count order_items on non-deleted orders where warehouse_id IS NULL.",
            "SELECT COUNT(*) AS unassigned_wh_items "
            "FROM order_items oi JOIN orders o ON oi.order_id = o.order_id "
            "WHERE o.deleted_at IS NULL AND oi.warehouse_id IS NULL;",
            False,
        ),
        (
            "tier_2_joins_soft_delete",
            "Return product sku and total units ordered across all confirmed, non-deleted orders, keeping only products with total units >= 15, ordered by total units DESC, sku ASC.",
            "SELECT p.sku, SUM(oi.quantity) AS total_units "
            "FROM products p "
            "JOIN order_items oi ON p.product_id = oi.product_id "
            "JOIN orders o ON oi.order_id = o.order_id "
            "WHERE o.deleted_at IS NULL AND o.status = 'confirmed' "
            "GROUP BY p.sku HAVING SUM(oi.quantity) >= 15 "
            "ORDER BY total_units DESC, p.sku ASC;",
            True,
        ),
        (
            "tier_2_joins_soft_delete",
            "Sum shipping_cents (coalescing NULL to 0) for shipped, non-deleted orders grouped by customer region (active customers only).",
            "SELECT c.region, SUM(COALESCE(o.shipping_cents, 0)) AS total_shipping_cents "
            "FROM orders o JOIN customers c ON o.customer_id = c.customer_id "
            "WHERE o.deleted_at IS NULL AND c.deleted_at IS NULL AND o.status = 'shipped' "
            "GROUP BY c.region;",
            False,
        ),
        (
            "tier_2_joins_soft_delete",
            "Count how many distinct products appear in inventory_snapshots for active warehouses on 2025-11-01 UTC.",
            "SELECT COUNT(DISTINCT s.product_id) AS tracked_products "
            "FROM inventory_snapshots s JOIN warehouses w ON s.warehouse_id = w.warehouse_id "
            "WHERE w.is_active = TRUE AND s.captured_at = TIMESTAMPTZ '2025-11-01 00:00:00+00';",
            False,
        ),
        (
            "tier_2_joins_soft_delete",
            "Find total refunded cents per product category for item-level processed refunds (order_item_id IS NOT NULL) on non-deleted orders.",
            "SELECT p.category, SUM(r.refund_cents) AS item_refund_cents "
            "FROM refunds r "
            "JOIN orders o ON r.order_id = o.order_id "
            "JOIN order_items oi ON r.order_item_id = oi.order_item_id "
            "JOIN products p ON oi.product_id = p.product_id "
            "WHERE r.processed_at IS NOT NULL AND o.deleted_at IS NULL "
            "GROUP BY p.category;",
            False,
        ),
        # ---------------- TIER 3: CTEs & Window Functions (20 tasks) ----------------
        (
            "tier_3_ctes_windows",
            "Using a CTE and ROW_NUMBER(), find the latest inventory snapshot per (warehouse_id, product_id) and return total quantity_on_hand across all active warehouses.",
            "WITH latest_inv AS ("
            "SELECT s.warehouse_id, s.product_id, s.quantity_on_hand, "
            "ROW_NUMBER() OVER (PARTITION BY s.warehouse_id, s.product_id ORDER BY s.captured_at DESC) AS rn "
            "FROM inventory_snapshots s JOIN warehouses w ON s.warehouse_id = w.warehouse_id "
            "WHERE w.is_active = TRUE"
            ") SELECT SUM(quantity_on_hand) AS latest_total_on_hand FROM latest_inv WHERE rn = 1;",
            False,
        ),
        (
            "tier_3_ctes_windows",
            "Compute net order revenue (item subtotal - COALESCE(discount_cents,0) + COALESCE(shipping_cents,0) - processed refunds) per order for non-deleted, non-cancelled USD orders, and return the top 5 order_ids by net revenue DESC.",
            "WITH item_totals AS ("
            "SELECT order_id, SUM(quantity * unit_price_cents) AS items_cents FROM order_items GROUP BY order_id"
            "), ref_totals AS ("
            "SELECT order_id, SUM(refund_cents) AS ref_cents FROM refunds WHERE processed_at IS NOT NULL GROUP BY order_id"
            ") SELECT o.order_id, "
            "(COALESCE(it.items_cents, 0) - COALESCE(o.discount_cents, 0) + COALESCE(o.shipping_cents, 0) - COALESCE(rt.ref_cents, 0)) AS net_cents "
            "FROM orders o "
            "LEFT JOIN item_totals it ON o.order_id = it.order_id "
            "LEFT JOIN ref_totals rt ON o.order_id = rt.order_id "
            "WHERE o.deleted_at IS NULL AND o.status <> 'cancelled' AND o.currency = 'USD' "
            "ORDER BY net_cents DESC, o.order_id ASC LIMIT 5;",
            True,
        ),
        (
            "tier_3_ctes_windows",
            "Rank product categories by total shipped item revenue (non-deleted orders) using RANK(), returning category, revenue_cents, and revenue_rank ordered by revenue_rank ASC.",
            "WITH cat_rev AS ("
            "SELECT p.category, SUM(oi.quantity * oi.unit_price_cents) AS revenue_cents "
            "FROM order_items oi JOIN orders o ON oi.order_id = o.order_id "
            "JOIN products p ON oi.product_id = p.product_id "
            "WHERE o.deleted_at IS NULL AND o.status = 'shipped' GROUP BY p.category"
            ") SELECT category, revenue_cents, RANK() OVER (ORDER BY revenue_cents DESC) AS revenue_rank "
            "FROM cat_rev ORDER BY revenue_rank ASC, category ASC;",
            True,
        ),
        (
            "tier_3_ctes_windows",
            "For each product category, find the single most expensive active product (category, sku, unit_price_cents) using ROW_NUMBER(), ordered by category ASC.",
            "WITH ranked AS ("
            "SELECT category, sku, unit_price_cents, "
            "ROW_NUMBER() OVER (PARTITION BY category ORDER BY unit_price_cents DESC, sku ASC) AS rn "
            "FROM products WHERE discontinued_at IS NULL"
            ") SELECT category, sku, unit_price_cents FROM ranked WHERE rn = 1 ORDER BY category ASC;",
            True,
        ),
        (
            "tier_3_ctes_windows",
            "Compute the monthly count of non-deleted orders and a cumulative running total of orders ordered by month ASC.",
            "WITH monthly AS ("
            "SELECT DATE_TRUNC('month', created_at) AS month_start, COUNT(*) AS order_cnt "
            "FROM orders WHERE deleted_at IS NULL GROUP BY 1"
            ") SELECT month_start, order_cnt, SUM(order_cnt) OVER (ORDER BY month_start) AS running_orders "
            "FROM monthly ORDER BY month_start ASC;",
            True,
        ),
        (
            "tier_3_ctes_windows",
            "For each active customer region, find the customer_id with the highest total paid invoice amount (non-deleted orders/customers), ordered by region ASC.",
            "WITH cust_paid AS ("
            "SELECT c.region, c.customer_id, SUM(i.amount_due_cents) AS paid_cents "
            "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
            "JOIN invoices i ON o.order_id = i.order_id "
            "WHERE c.deleted_at IS NULL AND o.deleted_at IS NULL AND i.status = 'paid' "
            "GROUP BY c.region, c.customer_id"
            "), ranked AS ("
            "SELECT region, customer_id, paid_cents, "
            "ROW_NUMBER() OVER (PARTITION BY region ORDER BY paid_cents DESC, customer_id ASC) AS rn "
            "FROM cust_paid"
            ") SELECT region, customer_id, paid_cents FROM ranked WHERE rn = 1 ORDER BY region ASC;",
            True,
        ),
        (
            "tier_3_ctes_windows",
            "Calculate the month-over-month change (LAG) in paid invoice amount_due_cents across all non-deleted orders, ordered by invoice month ASC.",
            "WITH monthly_paid AS ("
            "SELECT DATE_TRUNC('month', i.issued_at) AS mth, SUM(i.amount_due_cents) AS paid_cents "
            "FROM invoices i JOIN orders o ON i.order_id = o.order_id "
            "WHERE i.status = 'paid' AND o.deleted_at IS NULL GROUP BY 1"
            ") SELECT mth, paid_cents, paid_cents - LAG(paid_cents) OVER (ORDER BY mth) AS mom_delta "
            "FROM monthly_paid ORDER BY mth ASC;",
            True,
        ),
        (
            "tier_3_ctes_windows",
            "Using a CTE, compute each active warehouse's share (0 to 1) of total available inventory (quantity_on_hand - reserved_qty) on 2025-12-01 UTC.",
            "WITH wh_avail AS ("
            "SELECT w.code, SUM(s.quantity_on_hand - s.reserved_qty) AS avail "
            "FROM warehouses w JOIN inventory_snapshots s ON w.warehouse_id = s.warehouse_id "
            "WHERE w.is_active = TRUE AND s.captured_at = TIMESTAMPTZ '2025-12-01 00:00:00+00' "
            "GROUP BY w.code"
            ") SELECT code, avail::FLOAT / SUM(avail) OVER () AS share FROM wh_avail;",
            False,
        ),
        (
            "tier_3_ctes_windows",
            "Find customers whose total non-deleted order count exceeds the average non-deleted order count across all active customers who placed at least one order.",
            "WITH cust_orders AS ("
            "SELECT c.customer_id, COUNT(o.order_id) AS cnt "
            "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
            "WHERE c.deleted_at IS NULL AND o.deleted_at IS NULL GROUP BY c.customer_id"
            ") SELECT customer_id, cnt FROM cust_orders WHERE cnt > (SELECT AVG(cnt) FROM cust_orders);",
            False,
        ),
        (
            "tier_3_ctes_windows",
            "For each product, calculate the net change in quantity_on_hand between 2025-10-01 and 2025-12-01 across all warehouses, returning product_id and delta_qty.",
            "WITH oct AS ("
            "SELECT product_id, SUM(quantity_on_hand) AS q_oct FROM inventory_snapshots "
            "WHERE captured_at = TIMESTAMPTZ '2025-10-01 00:00:00+00' GROUP BY product_id"
            "), dec AS ("
            "SELECT product_id, SUM(quantity_on_hand) AS q_dec FROM inventory_snapshots "
            "WHERE captured_at = TIMESTAMPTZ '2025-12-01 00:00:00+00' GROUP BY product_id"
            ") SELECT dec.product_id, dec.q_dec - oct.q_oct AS delta_qty "
            "FROM dec JOIN oct ON dec.product_id = oct.product_id;",
            False,
        ),
        (
            "tier_3_ctes_windows",
            "Using DENSE_RANK(), return the top 2 refund reasons by total processed refund_cents on non-deleted orders, ordered by total refund DESC.",
            "WITH ref_by_reason AS ("
            "SELECT r.reason, SUM(r.refund_cents) AS total_cents "
            "FROM refunds r JOIN orders o ON r.order_id = o.order_id "
            "WHERE r.processed_at IS NOT NULL AND o.deleted_at IS NULL GROUP BY r.reason"
            "), ranked AS ("
            "SELECT reason, total_cents, DENSE_RANK() OVER (ORDER BY total_cents DESC) AS drk "
            "FROM ref_by_reason"
            ") SELECT reason, total_cents FROM ranked WHERE drk <= 2 ORDER BY total_cents DESC, reason ASC;",
            True,
        ),
        (
            "tier_3_ctes_windows",
            "Compute the average number of days between invoice issued_at and paid_at for paid invoices on non-deleted orders, grouped by customer region.",
            "WITH pay_lag AS ("
            "SELECT c.region, EXTRACT(EPOCH FROM (i.paid_at - i.issued_at)) / 86400.0 AS days_to_pay "
            "FROM invoices i JOIN orders o ON i.order_id = o.order_id "
            "JOIN customers c ON o.customer_id = c.customer_id "
            "WHERE i.status = 'paid' AND i.paid_at IS NOT NULL AND o.deleted_at IS NULL AND c.deleted_at IS NULL"
            ") SELECT region, AVG(days_to_pay) AS avg_days_to_pay FROM pay_lag GROUP BY region;",
            False,
        ),
        (
            "tier_3_ctes_windows",
            "Return each currency and the percentage (0 to 100) of non-deleted orders in that currency that are cancelled.",
            "WITH curr_stats AS ("
            "SELECT currency, COUNT(*) AS total_ord, "
            "COUNT(*) FILTER (WHERE status = 'cancelled') AS canc_ord "
            "FROM orders WHERE deleted_at IS NULL GROUP BY currency"
            ") SELECT currency, (100.0 * canc_ord / total_ord) AS cancel_pct FROM curr_stats;",
            False,
        ),
        (
            "tier_3_ctes_windows",
            "Find the 2nd highest unit_price_cents among active products in each category using DENSE_RANK(), ordered by category ASC.",
            "WITH priced AS ("
            "SELECT category, unit_price_cents, "
            "DENSE_RANK() OVER (PARTITION BY category ORDER BY unit_price_cents DESC) AS rnk "
            "FROM products WHERE discontinued_at IS NULL"
            ") SELECT DISTINCT category, unit_price_cents FROM priced WHERE rnk = 2 ORDER BY category ASC;",
            True,
        ),
        (
            "tier_3_ctes_windows",
            "For each active customer who placed at least 2 non-deleted orders, compute the average hours between consecutive orders using LAG().",
            "WITH ordered AS ("
            "SELECT o.customer_id, o.created_at, "
            "LAG(o.created_at) OVER (PARTITION BY o.customer_id ORDER BY o.created_at) AS prev_at "
            "FROM orders o JOIN customers c ON o.customer_id = c.customer_id "
            "WHERE o.deleted_at IS NULL AND c.deleted_at IS NULL"
            ") SELECT customer_id, AVG(EXTRACT(EPOCH FROM (created_at - prev_at)) / 3600.0) AS avg_gap_hours "
            "FROM ordered WHERE prev_at IS NOT NULL GROUP BY customer_id;",
            False,
        ),
        (
            "tier_3_ctes_windows",
            "Compute total tax cents (SUM(quantity * unit_price_cents * COALESCE(tax_bps, 0) / 10000.0)) per currency for non-deleted, non-cancelled orders.",
            "WITH item_tax AS ("
            "SELECT o.currency, (oi.quantity * oi.unit_price_cents * COALESCE(oi.tax_bps, 0) / 10000.0) AS tax_cents "
            "FROM order_items oi JOIN orders o ON oi.order_id = o.order_id "
            "WHERE o.deleted_at IS NULL AND o.status <> 'cancelled'"
            ") SELECT currency, SUM(tax_cents) AS total_tax_cents FROM item_tax GROUP BY currency;",
            False,
        ),
        (
            "tier_3_ctes_windows",
            "Find the top 3 products (product_id, total_rev) by gross item revenue on non-deleted orders where the product is still active (not discontinued), ordered by total_rev DESC.",
            "WITH prod_rev AS ("
            "SELECT p.product_id, SUM(oi.quantity * oi.unit_price_cents) AS total_rev "
            "FROM products p JOIN order_items oi ON p.product_id = oi.product_id "
            "JOIN orders o ON oi.order_id = o.order_id "
            "WHERE p.discontinued_at IS NULL AND o.deleted_at IS NULL "
            "GROUP BY p.product_id"
            ") SELECT product_id, total_rev FROM prod_rev ORDER BY total_rev DESC, product_id ASC LIMIT 3;",
            True,
        ),
        (
            "tier_3_ctes_windows",
            "Compute the ratio of processed refund_cents to paid invoice amount_due_cents per currency on non-deleted orders.",
            "WITH paid AS ("
            "SELECT o.currency, SUM(i.amount_due_cents) AS paid_cents "
            "FROM invoices i JOIN orders o ON i.order_id = o.order_id "
            "WHERE i.status = 'paid' AND o.deleted_at IS NULL GROUP BY o.currency"
            "), ref AS ("
            "SELECT o.currency, SUM(r.refund_cents) AS ref_cents "
            "FROM refunds r JOIN orders o ON r.order_id = o.order_id "
            "WHERE r.processed_at IS NOT NULL AND o.deleted_at IS NULL GROUP BY o.currency"
            ") SELECT p.currency, COALESCE(r.ref_cents, 0)::FLOAT / p.paid_cents AS refund_ratio "
            "FROM paid p LEFT JOIN ref r ON p.currency = r.currency;",
            False,
        ),
        (
            "tier_3_ctes_windows",
            "Using a CTE, count how many non-deleted orders have an invoice amount_due_cents that differs from (SUM(item subtotal) - COALESCE(discount,0) + COALESCE(shipping,0)).",
            "WITH expected AS ("
            "SELECT o.order_id, "
            "GREATEST(1000, SUM(oi.quantity * oi.unit_price_cents) - COALESCE(o.discount_cents, 0) + COALESCE(o.shipping_cents, 0)) AS calc_due "
            "FROM orders o JOIN order_items oi ON o.order_id = oi.order_id "
            "WHERE o.deleted_at IS NULL GROUP BY o.order_id, o.discount_cents, o.shipping_cents"
            ") SELECT COUNT(*) AS mismatched_invoices "
            "FROM invoices i JOIN expected e ON i.order_id = e.order_id "
            "WHERE i.amount_due_cents <> e.calc_due;",
            False,
        ),
        (
            "tier_3_ctes_windows",
            "For each warehouse_id, find the snapshot date (captured_at) with the highest total reserved_qty, ordered by warehouse_id ASC.",
            "WITH wh_res AS ("
            "SELECT warehouse_id, captured_at, SUM(reserved_qty) AS total_res "
            "FROM inventory_snapshots GROUP BY warehouse_id, captured_at"
            "), ranked AS ("
            "SELECT warehouse_id, captured_at, total_res, "
            "ROW_NUMBER() OVER (PARTITION BY warehouse_id ORDER BY total_res DESC, captured_at DESC) AS rn "
            "FROM wh_res"
            ") SELECT warehouse_id, captured_at, total_res FROM ranked WHERE rn = 1 ORDER BY warehouse_id ASC;",
            True,
        ),
        # ---------------- TIER 4: Adversarial Edge Cases (20 tasks) ----------------
        (
            "tier_4_adversarial_edge_cases",
            "Compute gross item revenue grouped strictly by currency (never mixing USD, EUR, INR) for active customers and non-deleted, non-cancelled orders, ordered by currency ASC.",
            "SELECT o.currency, SUM(oi.quantity * oi.unit_price_cents) AS gross_cents "
            "FROM orders o "
            "JOIN customers c ON o.customer_id = c.customer_id "
            "JOIN order_items oi ON o.order_id = oi.order_id "
            "WHERE c.deleted_at IS NULL AND o.deleted_at IS NULL AND o.status <> 'cancelled' "
            "GROUP BY o.currency ORDER BY o.currency ASC;",
            True,
        ),
        (
            "tier_4_adversarial_edge_cases",
            "Find all active customers (customer_id, email) who have ZERO non-cancelled, non-deleted orders (including customers with no orders at all AND customers whose only orders are cancelled), ordered by customer_id ASC.",
            "SELECT c.customer_id, c.email FROM customers c "
            "WHERE c.deleted_at IS NULL AND NOT EXISTS ("
            "SELECT 1 FROM orders o WHERE o.customer_id = c.customer_id "
            "AND o.deleted_at IS NULL AND o.status <> 'cancelled'"
            ") ORDER BY c.customer_id ASC;",
            True,
        ),
        (
            "tier_4_adversarial_edge_cases",
            "Identify email addresses that appear on BOTH a soft-deleted customer record and an active customer record, returning email ordered alphabetically.",
            "SELECT c1.email FROM customers c1 "
            "JOIN customers c2 ON c1.email = c2.email "
            "WHERE c1.deleted_at IS NULL AND c2.deleted_at IS NOT NULL "
            "GROUP BY c1.email ORDER BY c1.email ASC;",
            True,
        ),
        (
            "tier_4_adversarial_edge_cases",
            "Split processed refunds on non-deleted orders into 'order_level' (order_item_id IS NULL) vs 'item_level' (order_item_id IS NOT NULL) and return refund_scope, refund_count, and total_refund_cents.",
            "SELECT CASE WHEN r.order_item_id IS NULL THEN 'order_level' ELSE 'item_level' END AS refund_scope, "
            "COUNT(*) AS refund_count, SUM(r.refund_cents) AS total_refund_cents "
            "FROM refunds r JOIN orders o ON r.order_id = o.order_id "
            "WHERE r.processed_at IS NOT NULL AND o.deleted_at IS NULL "
            "GROUP BY 1;",
            False,
        ),
        (
            "tier_4_adversarial_edge_cases",
            "Count non-deleted orders that belong to soft-deleted customers (orphan active orders).",
            "SELECT COUNT(*) AS orphan_orders "
            "FROM orders o JOIN customers c ON o.customer_id = c.customer_id "
            "WHERE o.deleted_at IS NULL AND c.deleted_at IS NOT NULL;",
            False,
        ),
        (
            "tier_4_adversarial_edge_cases",
            "Compute net billable cents per currency (paid invoice amount minus processed refunds, excluding void invoices and soft-deleted orders/customers) ordered by currency ASC.",
            "WITH inv AS ("
            "SELECT o.order_id, o.currency, i.amount_due_cents "
            "FROM invoices i JOIN orders o ON i.order_id = o.order_id "
            "JOIN customers c ON o.customer_id = c.customer_id "
            "WHERE i.status = 'paid' AND o.deleted_at IS NULL AND c.deleted_at IS NULL"
            "), ref AS ("
            "SELECT order_id, SUM(refund_cents) AS ref_cents "
            "FROM refunds WHERE processed_at IS NOT NULL GROUP BY order_id"
            ") SELECT inv.currency, SUM(inv.amount_due_cents - COALESCE(ref.ref_cents, 0)) AS net_billable_cents "
            "FROM inv LEFT JOIN ref ON inv.order_id = ref.order_id "
            "GROUP BY inv.currency ORDER BY inv.currency ASC;",
            True,
        ),
        (
            "tier_4_adversarial_edge_cases",
            "List active customers whose email collides with a soft-deleted customer AND return their combined non-deleted order count (counting only the active customer_id's orders), ordered by customer_id ASC.",
            "WITH dup_emails AS ("
            "SELECT email FROM customers WHERE deleted_at IS NOT NULL"
            ") SELECT c.customer_id, c.email, COUNT(o.order_id) AS active_order_cnt "
            "FROM customers c LEFT JOIN orders o ON c.customer_id = o.customer_id AND o.deleted_at IS NULL "
            "WHERE c.deleted_at IS NULL AND c.email IN (SELECT email FROM dup_emails) "
            "GROUP BY c.customer_id, c.email ORDER BY c.customer_id ASC;",
            True,
        ),
        (
            "tier_4_adversarial_edge_cases",
            "Find products that have NEVER been sold in any non-deleted, non-cancelled order (return count of such products).",
            "SELECT COUNT(*) AS unsold_products FROM products p "
            "WHERE NOT EXISTS ("
            "SELECT 1 FROM order_items oi JOIN orders o ON oi.order_id = o.order_id "
            "WHERE oi.product_id = p.product_id AND o.deleted_at IS NULL AND o.status <> 'cancelled'"
            ");",
            False,
        ),
        (
            "tier_4_adversarial_edge_cases",
            "For each currency, compute total discount_cents on non-deleted orders where discount_cents IS NOT NULL vs count of orders where discount_cents IS NULL.",
            "SELECT currency, "
            "SUM(COALESCE(discount_cents, 0)) AS sum_discounts, "
            "COUNT(*) FILTER (WHERE discount_cents IS NULL) AS null_discount_orders "
            "FROM orders WHERE deleted_at IS NULL GROUP BY currency;",
            False,
        ),
        (
            "tier_4_adversarial_edge_cases",
            "Find orders (non-deleted) that have BOTH an unpaid ('open' or 'overdue') invoice AND at least one processed refund, returning order_id ordered ASC.",
            "SELECT DISTINCT o.order_id FROM orders o "
            "JOIN invoices i ON o.order_id = i.order_id "
            "JOIN refunds r ON o.order_id = r.order_id "
            "WHERE o.deleted_at IS NULL AND i.status IN ('open', 'overdue') AND r.processed_at IS NOT NULL "
            "ORDER BY o.order_id ASC;",
            True,
        ),
        (
            "tier_4_adversarial_edge_cases",
            "Calculate the average unit_price_cents of active products vs discontinued products, ensuring NULL cost_cents products are still included.",
            "SELECT CASE WHEN discontinued_at IS NULL THEN 'active' ELSE 'discontinued' END AS product_state, "
            "AVG(unit_price_cents) AS avg_unit_price "
            "FROM products GROUP BY 1;",
            False,
        ),
        (
            "tier_4_adversarial_edge_cases",
            "Compute the percentage of order_items on non-deleted orders that have a NULL warehouse_id, returning a single float between 0 and 100.",
            "SELECT 100.0 * COUNT(*) FILTER (WHERE oi.warehouse_id IS NULL) / COUNT(*) AS null_wh_pct "
            "FROM order_items oi JOIN orders o ON oi.order_id = o.order_id "
            "WHERE o.deleted_at IS NULL;",
            False,
        ),
        (
            "tier_4_adversarial_edge_cases",
            "For active warehouses, detect if any product had reserved_qty > quantity_on_hand on 2025-12-01 UTC; return the count of such oversold rows.",
            "SELECT COUNT(*) AS oversold_rows "
            "FROM inventory_snapshots s JOIN warehouses w ON s.warehouse_id = w.warehouse_id "
            "WHERE w.is_active = TRUE AND s.captured_at = TIMESTAMPTZ '2025-12-01 00:00:00+00' "
            "AND s.reserved_qty > s.quantity_on_hand;",
            False,
        ),
        (
            "tier_4_adversarial_edge_cases",
            "Return each customer tier (coalescing NULL to 'unknown') and the count of active customers in that tier who have placed zero non-deleted orders.",
            "SELECT COALESCE(c.tier, 'unknown') AS tier_label, COUNT(*) AS zero_order_customers "
            "FROM customers c "
            "WHERE c.deleted_at IS NULL AND NOT EXISTS ("
            "SELECT 1 FROM orders o WHERE o.customer_id = c.customer_id AND o.deleted_at IS NULL"
            ") GROUP BY COALESCE(c.tier, 'unknown');",
            False,
        ),
        (
            "tier_4_adversarial_edge_cases",
            "Find the total refund_cents of UNPROCESSED refunds (processed_at IS NULL) grouped by order currency for non-deleted orders.",
            "SELECT o.currency, SUM(r.refund_cents) AS pending_refund_cents "
            "FROM refunds r JOIN orders o ON r.order_id = o.order_id "
            "WHERE r.processed_at IS NULL AND o.deleted_at IS NULL "
            "GROUP BY o.currency;",
            False,
        ),
        (
            "tier_4_adversarial_edge_cases",
            "Return order_items count fulfilled by INACTIVE warehouses on non-deleted, non-cancelled orders.",
            "SELECT COUNT(*) AS inactive_wh_items "
            "FROM order_items oi "
            "JOIN warehouses w ON oi.warehouse_id = w.warehouse_id "
            "JOIN orders o ON oi.order_id = o.order_id "
            "WHERE w.is_active = FALSE AND o.deleted_at IS NULL AND o.status <> 'cancelled';",
            False,
        ),
        (
            "tier_4_adversarial_edge_cases",
            "For each currency, find the maximum single-order gross item value (avoiding fan-out with refunds) across non-deleted, non-cancelled orders, ordered by currency ASC.",
            "WITH order_gross AS ("
            "SELECT o.order_id, o.currency, SUM(oi.quantity * oi.unit_price_cents) AS gross_cents "
            "FROM orders o JOIN order_items oi ON o.order_id = oi.order_id "
            "WHERE o.deleted_at IS NULL AND o.status <> 'cancelled' "
            "GROUP BY o.order_id, o.currency"
            ") SELECT currency, MAX(gross_cents) AS max_order_gross FROM order_gross "
            "GROUP BY currency ORDER BY currency ASC;",
            True,
        ),
        (
            "tier_4_adversarial_edge_cases",
            "Compute total order value (SUM(quantity * unit_price_cents)) without double-counting when joining orders to refunds, for partially_refunded non-deleted orders.",
            "WITH item_sum AS ("
            "SELECT order_id, SUM(quantity * unit_price_cents) AS gross_cents FROM order_items GROUP BY order_id"
            ") SELECT SUM(it.gross_cents) AS total_partial_ref_gross "
            "FROM orders o JOIN item_sum it ON o.order_id = it.order_id "
            "WHERE o.deleted_at IS NULL AND o.status = 'partially_refunded';",
            False,
        ),
        (
            "tier_4_adversarial_edge_cases",
            "Find active customers (customer_id) who have placed orders in at least 2 different currencies (non-deleted orders), returning count of such multi-currency customers.",
            "SELECT COUNT(*) AS multi_currency_customers FROM ("
            "SELECT o.customer_id FROM orders o JOIN customers c ON o.customer_id = c.customer_id "
            "WHERE o.deleted_at IS NULL AND c.deleted_at IS NULL "
            "GROUP BY o.customer_id HAVING COUNT(DISTINCT o.currency) >= 2"
            ") sub;",
            False,
        ),
        (
            "tier_4_adversarial_edge_cases",
            "Compute the exact difference between total invoiced amount_due_cents (non-void invoices) and total processed refund_cents across non-deleted orders, grouped by currency.",
            "WITH inv_c AS ("
            "SELECT o.currency, SUM(i.amount_due_cents) AS inv_cents "
            "FROM invoices i JOIN orders o ON i.order_id = o.order_id "
            "WHERE i.status <> 'void' AND o.deleted_at IS NULL GROUP BY o.currency"
            "), ref_c AS ("
            "SELECT o.currency, SUM(r.refund_cents) AS ref_cents "
            "FROM refunds r JOIN orders o ON r.order_id = o.order_id "
            "WHERE r.processed_at IS NOT NULL AND o.deleted_at IS NULL GROUP BY o.currency"
            ") SELECT inv_c.currency, inv_c.inv_cents - COALESCE(ref_c.ref_cents, 0) AS net_cents "
            "FROM inv_c LEFT JOIN ref_c ON inv_c.currency = ref_c.currency;",
            False,
        ),
    ]


def _synthesize_adaptive_tier4_tasks(
    failures_path: Path,
    oracle: OracleSandbox,
) -> list[TaskSpec]:
    """Read solver failure logs, find top error tables/constructs, and synthesize Tier 4 tasks."""
    if not failures_path.exists():
        return []
    table_errors: Counter[str] = Counter()
    with failures_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("passed", True):
                for tbl in row.get("required_tables", []):
                    table_errors[tbl] += 1

    if not table_errors:
        return []

    top_table = table_errors.most_common(1)[0][0]
    adaptive_candidates = [
        (
            f"Adaptive Tier 4 drill targeting '{top_table}': count non-deleted orders with "
            "NULL shipping_cents that have at least one processed refund.",
            "SELECT COUNT(DISTINCT o.order_id) AS cnt FROM orders o "
            "JOIN refunds r ON o.order_id = r.order_id "
            "WHERE o.deleted_at IS NULL AND o.shipping_cents IS NULL "
            "AND r.processed_at IS NOT NULL;",
            False,
        ),
        (
            f"Adaptive Tier 4 drill targeting '{top_table}': sum processed refund_cents "
            "where order_item_id IS NULL grouped by order currency for non-deleted orders.",
            "SELECT o.currency, SUM(r.refund_cents) AS order_level_ref_cents "
            "FROM refunds r JOIN orders o ON r.order_id = o.order_id "
            "WHERE r.processed_at IS NOT NULL AND r.order_item_id IS NULL "
            "AND o.deleted_at IS NULL GROUP BY o.currency;",
            False,
        ),
    ]

    synthesized: list[TaskSpec] = []
    for idx, (prompt, sql, ord_sens) in enumerate(adaptive_candidates, start=1):
        res = oracle.execute_readonly(sql)
        if not res.ok:
            continue
        synthesized.append(
            TaskSpec(
                task_id=f"adaptive_t4_{idx:03d}",
                tier="tier_4_adversarial_edge_cases",
                source="challenger_grounded",
                prompt=prompt,
                reference_sql=sql,
                required_tables=extract_required_tables(sql),
                order_sensitive=ord_sens,
                template_fingerprint=compute_template_fingerprint(sql),
                split="train",
            )
        )
    return synthesized


def _write_jsonl(path: Path, tasks: list[TaskSpec]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(t.model_dump_json() + "\n")


def build_curriculum_datasets(
    curriculum_cfg: CurriculumConfig,
    sandbox_cfg: SandboxConfig,
    out_dir: Path,
    from_failures_path: Path | None = None,
) -> dict[str, Any]:
    """Generate, Oracle-verify, and zero-leakage split the full curriculum dataset."""
    oracle = OracleSandbox(sandbox_cfg)
    if not oracle.healthcheck():
        raise RuntimeError("Execution Oracle is not reachable. Run `docker compose up -d --wait`.")

    schema_stats = _introspect_schema_stats(oracle)
    raw_bank = _candidate_task_bank()

    verified_tasks: list[TaskSpec] = []
    tier_counts: Counter[str] = Counter()

    for idx, (tier, prompt, ref_sql, ord_sens) in enumerate(raw_bank, start=1):
        limit = curriculum_cfg.target_tasks_per_tier.get(tier, 20)
        if tier_counts[tier] >= limit:
            continue
        res = oracle.execute_readonly(ref_sql)
        if not res.ok:
            raise RuntimeError(
                f"Reference SQL failed Oracle verification for task {idx}: {res.error_message}"
            )
        req_tables = extract_required_tables(ref_sql)
        fp = compute_template_fingerprint(ref_sql)
        verified_tasks.append(
            TaskSpec(
                task_id=f"sifter_{tier[:6]}_{idx:03d}",
                tier=tier,
                source="challenger_grounded",
                prompt=prompt,
                reference_sql=ref_sql,
                required_tables=req_tables,
                order_sensitive=ord_sens,
                template_fingerprint=fp,
                split="train",
            )
        )
        tier_counts[tier] += 1

    train, val, held_out = assign_zero_leakage_splits(
        verified_tasks,
        train_ratio=curriculum_cfg.splits.train,
        val_ratio=curriculum_cfg.splits.val,
        held_out_ratio=curriculum_cfg.splits.held_out,
        jaccard_threshold=curriculum_cfg.dedup_jaccard_threshold,
        seed=curriculum_cfg.seed,
    )

    adaptive_added = 0
    if from_failures_path is not None:
        adaptive_tasks = _synthesize_adaptive_tier4_tasks(from_failures_path, oracle)
        held_fps = {t.template_fingerprint for t in held_out}
        for at in adaptive_tasks:
            if at.template_fingerprint not in held_fps:
                train.append(at)
                adaptive_added += 1

    assert_zero_leakage(
        train, val, held_out, jaccard_threshold=curriculum_cfg.dedup_jaccard_threshold
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "train.jsonl", train)
    _write_jsonl(out_dir / "val.jsonl", val)
    _write_jsonl(out_dir / "held_out.jsonl", held_out)

    summary = {
        "schema_tables": schema_stats["tables"],
        "total_verified_tasks": len(train) + len(val) + len(held_out),
        "tier_counts": dict(tier_counts),
        "splits": {
            "train": len(train),
            "val": len(val),
            "held_out": len(held_out),
        },
        "adaptive_tier4_added": adaptive_added,
        "zero_leakage_verified": True,
    }
    (out_dir / "curriculum_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
