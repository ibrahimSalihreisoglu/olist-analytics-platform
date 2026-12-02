-- =====================================================================
-- Analytical layer on top of the raw Olist tables.
-- Raw tables -> dimension views -> order-level aggregates -> fact_orders
-- -> orders_clean (delivered orders only, used for delay analysis/modeling)
-- =====================================================================

-- One coordinate per zip prefix (raw geolocation has ~1M duplicated rows).
-- Coordinates outside Brazil's bounding box are dropped as data errors.
CREATE OR REPLACE VIEW geo_zip AS
SELECT geolocation_zip_code_prefix AS zip_prefix,
       AVG(geolocation_lat)        AS lat,
       AVG(geolocation_lng)        AS lng
FROM geolocation
WHERE geolocation_lat BETWEEN -34 AND 6
  AND geolocation_lng BETWEEN -74 AND -34
GROUP BY 1;

CREATE OR REPLACE VIEW dim_customer AS
SELECT customer_id,
       customer_unique_id,            -- the real person; customer_id is per order
       customer_zip_code_prefix AS zip_prefix,
       customer_city,
       customer_state
FROM customers;

CREATE OR REPLACE VIEW dim_seller AS
SELECT seller_id,
       seller_zip_code_prefix AS zip_prefix,
       seller_city,
       seller_state
FROM sellers;

CREATE OR REPLACE VIEW dim_product AS
SELECT p.product_id,
       COALESCE(t.product_category_name_english, p.product_category_name, 'unknown') AS category,
       p.product_weight_g,
       p.product_length_cm,
       p.product_height_cm,
       p.product_width_cm,
       p.product_photos_qty
FROM products p
LEFT JOIN product_category_name_translation t
       ON p.product_category_name = t.product_category_name;

-- One row per order, built from the item lines
CREATE OR REPLACE VIEW order_items_agg AS
SELECT oi.order_id,
       COUNT(*)                                   AS n_items,
       COUNT(DISTINCT oi.seller_id)               AS n_sellers,
       SUM(oi.price)                              AS items_value,
       SUM(oi.freight_value)                      AS freight_value,
       SUM(p.product_weight_g)                    AS total_weight_g,
       SUM(p.product_length_cm * p.product_height_cm * p.product_width_cm) AS total_volume_cm3,
       ARG_MAX(oi.seller_id, oi.price)            AS seller_id,      -- seller of the most expensive item
       ARG_MAX(p.category, oi.price)              AS main_category
FROM order_items oi
LEFT JOIN dim_product p ON oi.product_id = p.product_id
GROUP BY oi.order_id;

CREATE OR REPLACE VIEW payments_agg AS
SELECT order_id,
       SUM(payment_value)                     AS payment_value,
       MAX(payment_installments)              AS max_installments,
       ARG_MAX(payment_type, payment_value)   AS main_payment_type
FROM order_payments
GROUP BY order_id;

-- Some orders have more than one review: keep the most recent answer
CREATE OR REPLACE VIEW reviews_agg AS
SELECT order_id,
       ARG_MAX(review_score, CAST(review_answer_timestamp AS TIMESTAMP)) AS review_score
FROM order_reviews
GROUP BY order_id;

-- ---------------------------------------------------------------------
-- fact_orders: one row per order with everything needed for BI + modeling
-- ---------------------------------------------------------------------
CREATE OR REPLACE VIEW fact_orders AS
WITH base AS (
    SELECT o.order_id,
           o.customer_id,
           c.customer_unique_id,
           c.customer_state,
           c.customer_city,
           o.order_status,
           CAST(o.order_purchase_timestamp      AS TIMESTAMP) AS purchase_ts,
           CAST(o.order_approved_at             AS TIMESTAMP) AS approved_ts,
           CAST(o.order_delivered_carrier_date  AS TIMESTAMP) AS carrier_ts,
           CAST(o.order_delivered_customer_date AS TIMESTAMP) AS delivered_ts,
           CAST(o.order_estimated_delivery_date AS TIMESTAMP) AS estimated_ts,
           i.n_items, i.n_sellers, i.items_value, i.freight_value,
           i.total_weight_g, i.total_volume_cm3, i.seller_id, i.main_category,
           s.seller_state,
           pay.payment_value, pay.max_installments, pay.main_payment_type,
           r.review_score,
           cg.lat AS cust_lat, cg.lng AS cust_lng,
           sg.lat AS sell_lat, sg.lng AS sell_lng
    FROM orders o
    JOIN dim_customer c        ON o.customer_id = c.customer_id
    LEFT JOIN order_items_agg i ON o.order_id = i.order_id
    LEFT JOIN dim_seller s      ON i.seller_id = s.seller_id
    LEFT JOIN payments_agg pay  ON o.order_id = pay.order_id
    LEFT JOIN reviews_agg r     ON o.order_id = r.order_id
    LEFT JOIN geo_zip cg        ON c.zip_prefix = cg.zip_prefix
    LEFT JOIN geo_zip sg        ON s.zip_prefix = sg.zip_prefix
)
SELECT *,
       -- great-circle distance seller -> customer (haversine, km)
       6371 * 2 * ASIN(SQRT(
           POWER(SIN(RADIANS(cust_lat - sell_lat) / 2), 2) +
           COS(RADIANS(sell_lat)) * COS(RADIANS(cust_lat)) *
           POWER(SIN(RADIANS(cust_lng - sell_lng) / 2), 2)
       ))                                                          AS distance_km,
       DATE_DIFF('second', purchase_ts, estimated_ts)  / 86400.0   AS estimated_days,
       DATE_DIFF('second', purchase_ts, delivered_ts)  / 86400.0   AS delivery_days,
       DATE_DIFF('second', purchase_ts, approved_ts)   / 3600.0    AS approval_lag_hours,
       -- Delay is measured on calendar dates: delivering on the promised day is NOT late
       DATE_DIFF('day', CAST(estimated_ts AS DATE), CAST(delivered_ts AS DATE)) AS delay_days,
       CAST(delivered_ts AS DATE) > CAST(estimated_ts AS DATE)     AS is_late,
       CAST(DATE_TRUNC('month', purchase_ts) AS DATE)              AS purchase_month
FROM base;

-- Delivered orders with a delivery date: the population for delay analysis & modeling
CREATE OR REPLACE VIEW orders_clean AS
SELECT *
FROM fact_orders
WHERE order_status = 'delivered'
  AND delivered_ts IS NOT NULL
  AND purchase_ts  IS NOT NULL
  AND estimated_ts IS NOT NULL;
