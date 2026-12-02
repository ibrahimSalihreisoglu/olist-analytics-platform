-- Business questions answered in SQL (DuckDB dialect).
-- Each query starts with a "-- name:" marker so notebooks can load it by name.
-- Analysis window: 2017-01 .. 2018-08 (other months have very low volume).

-- name: monthly_kpis
WITH m AS (
    SELECT purchase_month,
           COUNT(*)                           AS orders,
           COUNT(DISTINCT customer_unique_id) AS customers,
           SUM(items_value)                   AS revenue,
           AVG(items_value)                   AS avg_order_value,
           AVG(review_score)                  AS avg_review,
           AVG(CASE WHEN is_late THEN 1.0 ELSE 0.0 END) AS late_rate
    FROM orders_clean
    WHERE purchase_month BETWEEN DATE '2017-01-01' AND DATE '2018-08-01'
    GROUP BY 1
)
SELECT *,
       ROUND(100.0 * (revenue - LAG(revenue) OVER (ORDER BY purchase_month))
             / LAG(revenue) OVER (ORDER BY purchase_month), 1) AS revenue_mom_pct
FROM m
ORDER BY purchase_month;

-- name: top_categories
SELECT main_category                                   AS category,
       COUNT(*)                                        AS orders,
       ROUND(SUM(items_value), 0)                      AS revenue,
       ROUND(100.0 * SUM(items_value) / SUM(SUM(items_value)) OVER (), 1) AS revenue_share_pct,
       ROUND(AVG(review_score), 2)                     AS avg_review
FROM orders_clean
WHERE main_category IS NOT NULL
GROUP BY 1
ORDER BY revenue DESC
LIMIT 10;

-- name: state_delivery
SELECT customer_state,
       COUNT(*)                                           AS orders,
       ROUND(AVG(delivery_days), 1)                       AS avg_delivery_days,
       ROUND(100.0 * AVG(CASE WHEN is_late THEN 1.0 ELSE 0.0 END), 2) AS late_pct,
       ROUND(AVG(review_score), 2)                        AS avg_review
FROM orders_clean
GROUP BY 1
HAVING COUNT(*) >= 100
ORDER BY late_pct DESC;

-- name: late_vs_review
SELECT CASE WHEN is_late THEN 'late' ELSE 'on time / early' END AS delivery,
       COUNT(*)                                                  AS orders,
       ROUND(AVG(review_score), 2)                               AS avg_review,
       ROUND(100.0 * AVG(CASE WHEN review_score <= 2 THEN 1.0 ELSE 0.0 END), 1) AS bad_review_pct
FROM orders_clean
WHERE review_score IS NOT NULL
GROUP BY 1
ORDER BY 1;

-- name: delay_bucket_review
SELECT CASE WHEN delay_days <= 0  THEN '1) on time or early'
            WHEN delay_days <= 3  THEN '2) 1-3 days late'
            WHEN delay_days <= 7  THEN '3) 4-7 days late'
            ELSE                       '4) 8+ days late' END AS bucket,
       COUNT(*)                                                AS orders,
       ROUND(AVG(review_score), 2)                             AS avg_review,
       ROUND(100.0 * AVG(CASE WHEN review_score <= 2 THEN 1.0 ELSE 0.0 END), 1) AS bad_review_pct
FROM orders_clean
WHERE review_score IS NOT NULL
GROUP BY 1
ORDER BY 1;

-- name: repeat_rate
WITH per_customer AS (
    SELECT customer_unique_id, COUNT(*) AS n_orders
    FROM fact_orders
    WHERE order_status = 'delivered'
    GROUP BY 1
)
SELECT COUNT(*)                                                    AS customers,
       SUM(CASE WHEN n_orders > 1 THEN 1 ELSE 0 END)               AS repeat_customers,
       ROUND(100.0 * AVG(CASE WHEN n_orders > 1 THEN 1.0 ELSE 0.0 END), 2) AS repeat_pct
FROM per_customer;

-- name: cohort_retention
WITH first_order AS (
    SELECT customer_unique_id, DATE_TRUNC('month', MIN(purchase_ts)) AS cohort_month
    FROM fact_orders
    WHERE order_status = 'delivered'
    GROUP BY 1
),
activity AS (
    SELECT DISTINCT customer_unique_id, DATE_TRUNC('month', purchase_ts) AS active_month
    FROM fact_orders
    WHERE order_status = 'delivered'
),
cohort_size AS (
    SELECT cohort_month, COUNT(*) AS cohort_customers FROM first_order GROUP BY 1
)
SELECT CAST(fo.cohort_month AS DATE)                                 AS cohort_month,
       DATE_DIFF('month', fo.cohort_month, a.active_month)           AS month_index,
       cs.cohort_customers,
       COUNT(DISTINCT a.customer_unique_id)                          AS active_customers,
       ROUND(100.0 * COUNT(DISTINCT a.customer_unique_id) / cs.cohort_customers, 2) AS retention_pct
FROM first_order fo
JOIN activity a      ON fo.customer_unique_id = a.customer_unique_id
JOIN cohort_size cs  ON fo.cohort_month = cs.cohort_month
WHERE fo.cohort_month BETWEEN TIMESTAMP '2017-01-01' AND TIMESTAMP '2018-03-01'
  AND DATE_DIFF('month', fo.cohort_month, a.active_month) <= 6
GROUP BY 1, 2, 3
ORDER BY 1, 2;

-- name: seller_scorecard
WITH s AS (
    SELECT seller_id,
           COUNT(*)                                                       AS orders,
           ROUND(SUM(items_value), 0)                                     AS revenue,
           ROUND(100.0 * AVG(CASE WHEN is_late THEN 1.0 ELSE 0.0 END), 1) AS late_pct,
           ROUND(AVG(review_score), 2)                                    AS avg_review
    FROM orders_clean
    WHERE seller_id IS NOT NULL
    GROUP BY 1
    HAVING COUNT(*) >= 30
)
SELECT *,
       RANK() OVER (ORDER BY late_pct DESC) AS late_rank
FROM s
ORDER BY late_rank
LIMIT 15;

-- name: payment_mix
SELECT main_payment_type                                   AS payment_type,
       COUNT(*)                                            AS orders,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1)  AS share_pct,
       ROUND(AVG(max_installments), 1)                     AS avg_installments,
       ROUND(AVG(payment_value), 0)                        AS avg_payment
FROM orders_clean
WHERE main_payment_type IS NOT NULL
GROUP BY 1
ORDER BY orders DESC;
