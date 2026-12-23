# Day 3 Verifier Mutation Audit — Discrepant Examples (Pass R1, Fail R2)

- **Audited splits:** data/processed/controlled/controlled_rl_120.jsonl, data/processed/controlled/controlled_val.jsonl (`216` tasks)
- **Total valid mutants:** `612`
- **Semantically wrong mutants (failed >= 1 fixture):** `464`
- **Passed R1 (base) but caught by R2 (suite):** `238` (`51.3%` of wrong mutants; `61.7%` of R1-passing mutants)
- **Caught by both R1 & R2:** `226`
- **Survived all fixtures (likely equivalent or unexposed):** `148`

## Breakdown by Mutation Type

| Mutation Type | Total | Wrong (>=1 fail) | Pass R1 / Fail R2 | Caught Both | Survived Both |
|---|---:|---:|---:|---:|---:|
| `count_col_to_count_star` | 59 | 50 | 35 | 15 | 9 |
| `drop_coalesce` | 71 | 44 | 28 | 16 | 27 |
| `drop_distinct` | 24 | 10 | 9 | 1 | 14 |
| `drop_tie_breaker` | 33 | 7 | 3 | 4 | 26 |
| `drop_year_filter` | 187 | 176 | 37 | 139 | 11 |
| `flip_order_direction` | 33 | 29 | 20 | 9 | 4 |
| `left_to_inner_join` | 86 | 67 | 46 | 21 | 19 |
| `move_on_predicate_to_where` | 71 | 59 | 43 | 16 | 12 |
| `naive_fanout_join` | 24 | 12 | 10 | 2 | 12 |
| `ratio_of_sums_to_avg_ratio` | 24 | 10 | 7 | 3 | 14 |

## 20 Inspected Discrepant Examples (Pass R1, Fail R2)

### 1. `retail_rl_train_0024` — `count_col_to_count_star` (retail / `top_k_ordered`)
- **Base profile:** `base_clean` | **Per-fixture matched:** `[True, False, False]` | **Reasons:** `['ok', 'value_mismatch', 'value_mismatch']`
- **Mutation:** Replaced COUNT(o.order_id) with COUNT(*)
- **Question:** List the top 5 stores by number of completed orders in 2024, ordered by order_count descending and store_id ascending on ties.
- **Gold SQL:**
```sql
SELECT s.store_id, COUNT(o.order_id) AS order_count FROM stores AS s LEFT JOIN orders AS o ON o.store_id = s.store_id AND o.status = 'completed' AND o.order_date LIKE '2024%' GROUP BY s.store_id ORDER BY order_count DESC, s.store_id ASC LIMIT 5
```
- **Mutated SQL (passed R1, failed R2):**
```sql
SELECT s.store_id, COUNT(*) AS order_count FROM stores AS s LEFT JOIN orders AS o ON o.store_id = s.store_id AND o.status = 'completed' AND o.order_date LIKE '2024%' GROUP BY s.store_id ORDER BY order_count DESC, s.store_id ASC LIMIT 5
```

### 2. `retail_rl_train_0064` — `drop_coalesce` (retail / `filtered_aggregate`)
- **Base profile:** `base_mixed` | **Per-fixture matched:** `[True, False, True]` | **Reasons:** `['ok', 'value_mismatch', 'ok']`
- **Mutation:** Dropped COALESCE(SUM(oi.quantity), 0) -> SUM(oi.quantity)
- **Question:** Compute total units (quantity) of home items in completed orders across the south region in 2024.
- **Gold SQL:**
```sql
SELECT COALESCE(SUM(oi.quantity), 0) AS total_units FROM order_items AS oi JOIN orders AS o ON o.order_id = oi.order_id JOIN stores AS s ON s.store_id = o.store_id WHERE s.region = 'south' AND o.status = 'completed' AND oi.category = 'home' AND o.order_date LIKE '2024%'
```
- **Mutated SQL (passed R1, failed R2):**
```sql
SELECT SUM(oi.quantity) AS total_units FROM order_items AS oi JOIN orders AS o ON o.order_id = oi.order_id JOIN stores AS s ON s.store_id = o.store_id WHERE s.region = 'south' AND o.status = 'completed' AND oi.category = 'home' AND o.order_date LIKE '2024%'
```

### 3. `maintenance_rl_train_0159` — `drop_distinct` (maintenance / `distinct_entity_count`)
- **Base profile:** `base_clean` | **Per-fixture matched:** `[True, True, False]` | **Reasons:** `['ok', 'ok', 'value_mismatch']`
- **Mutation:** Replaced COUNT(DISTINCT col) with COUNT(col)
- **Question:** For each asset_type in plant_a, how many distinct assets had a routine work order in 2025?
- **Gold SQL:**
```sql
SELECT a.asset_type, COUNT(DISTINCT w.asset_id) AS distinct_assets FROM work_orders AS w JOIN assets AS a ON a.asset_id = w.asset_id WHERE a.site_zone = 'plant_a' AND w.priority = 'routine' AND w.opened_at LIKE '2025%' GROUP BY a.asset_type
```
- **Mutated SQL (passed R1, failed R2):**
```sql
SELECT a.asset_type, COUNT(w.asset_id) AS distinct_assets FROM work_orders AS w JOIN assets AS a ON a.asset_id = w.asset_id WHERE a.site_zone = 'plant_a' AND w.priority = 'routine' AND w.opened_at LIKE '2025%' GROUP BY a.asset_type
```

### 4. `maintenance_val_0073` — `drop_tie_breaker` (maintenance / `having_ratio_threshold`)
- **Base profile:** `base_clean` | **Per-fixture matched:** `[True, True, True, True, False]` | **Reasons:** `['ok', 'ok', 'ok', 'ok', 'value_mismatch']`
- **Mutation:** Removed secondary ASC tie-breaker from ORDER BY
- **Question:** Which assets had at least 2 critical work order(s) in 2025? Return asset_id, wo_count, and total_downtime (0.0 if NULL), ordered by wo_count DESC, asset_id ASC.
- **Gold SQL:**
```sql
SELECT a.asset_id, COUNT(w.wo_id) AS wo_count, COALESCE(SUM(w.downtime_hours), 0.0) AS total_downtime FROM assets AS a JOIN work_orders AS w ON w.asset_id = a.asset_id WHERE w.priority = 'critical' AND w.opened_at LIKE '2025%' GROUP BY a.asset_id HAVING COUNT(w.wo_id) >= 2 ORDER BY wo_count DESC, a.asset_id ASC
```
- **Mutated SQL (passed R1, failed R2):**
```sql
SELECT a.asset_id, COUNT(w.wo_id) AS wo_count, COALESCE(SUM(w.downtime_hours), 0.0) AS total_downtime FROM assets AS a JOIN work_orders AS w ON w.asset_id = a.asset_id WHERE w.priority = 'critical' AND w.opened_at LIKE '2025%' GROUP BY a.asset_id HAVING COUNT(w.wo_id) >= 2 ORDER BY wo_count DESC
```

### 5. `retail_rl_train_0042` — `drop_year_filter` (retail / `weighted_rate`)
- **Base profile:** `base_clean` | **Per-fixture matched:** `[True, False, False]` | **Reasons:** `['ok', 'value_mismatch', 'value_mismatch']`
- **Mutation:** Dropped year predicate (AND o.order_date LIKE '2026%')
- **Question:** What is the quantity-weighted average unit price for completed apparel items at online stores in 2026?
- **Gold SQL:**
```sql
SELECT SUM(oi.quantity * oi.unit_price) * 1.0 / SUM(oi.quantity) AS weighted_price FROM order_items AS oi JOIN orders AS o ON o.order_id = oi.order_id JOIN stores AS s ON s.store_id = o.store_id WHERE s.channel = 'online' AND o.status = 'completed' AND oi.category = 'apparel' AND o.order_date LIKE '2026%'
```
- **Mutated SQL (passed R1, failed R2):**
```sql
SELECT SUM(oi.quantity * oi.unit_price) * 1.0 / SUM(oi.quantity) AS weighted_price FROM order_items AS oi JOIN orders AS o ON o.order_id = oi.order_id JOIN stores AS s ON s.store_id = o.store_id WHERE s.channel = 'online' AND o.status = 'completed' AND oi.category = 'apparel'
```

### 6. `retail_rl_train_0024` — `flip_order_direction` (retail / `top_k_ordered`)
- **Base profile:** `base_clean` | **Per-fixture matched:** `[True, False, False]` | **Reasons:** `['ok', 'value_mismatch', 'value_mismatch']`
- **Mutation:** Flipped primary ORDER BY from DESC to ASC
- **Question:** List the top 5 stores by number of completed orders in 2024, ordered by order_count descending and store_id ascending on ties.
- **Gold SQL:**
```sql
SELECT s.store_id, COUNT(o.order_id) AS order_count FROM stores AS s LEFT JOIN orders AS o ON o.store_id = s.store_id AND o.status = 'completed' AND o.order_date LIKE '2024%' GROUP BY s.store_id ORDER BY order_count DESC, s.store_id ASC LIMIT 5
```
- **Mutated SQL (passed R1, failed R2):**
```sql
SELECT s.store_id, COUNT(o.order_id) AS order_count FROM stores AS s LEFT JOIN orders AS o ON o.store_id = s.store_id AND o.status = 'completed' AND o.order_date LIKE '2024%' GROUP BY s.store_id ORDER BY order_count ASC, s.store_id ASC LIMIT 5
```

### 7. `retail_rl_train_0024` — `left_to_inner_join` (retail / `top_k_ordered`)
- **Base profile:** `base_clean` | **Per-fixture matched:** `[True, False, False]` | **Reasons:** `['ok', 'shape_mismatch', 'shape_mismatch']`
- **Mutation:** Replaced LEFT JOIN with INNER JOIN
- **Question:** List the top 5 stores by number of completed orders in 2024, ordered by order_count descending and store_id ascending on ties.
- **Gold SQL:**
```sql
SELECT s.store_id, COUNT(o.order_id) AS order_count FROM stores AS s LEFT JOIN orders AS o ON o.store_id = s.store_id AND o.status = 'completed' AND o.order_date LIKE '2024%' GROUP BY s.store_id ORDER BY order_count DESC, s.store_id ASC LIMIT 5
```
- **Mutated SQL (passed R1, failed R2):**
```sql
SELECT s.store_id, COUNT(o.order_id) AS order_count FROM stores AS s INNER JOIN orders AS o ON o.store_id = s.store_id AND o.status = 'completed' AND o.order_date LIKE '2024%' GROUP BY s.store_id ORDER BY order_count DESC, s.store_id ASC LIMIT 5
```

### 8. `retail_rl_train_0024` — `move_on_predicate_to_where` (retail / `top_k_ordered`)
- **Base profile:** `base_clean` | **Per-fixture matched:** `[True, False, False]` | **Reasons:** `['ok', 'shape_mismatch', 'shape_mismatch']`
- **Mutation:** Moved LEFT JOIN ON predicate (o.status = 'completed' AND o.order_date LIKE '2024%') into WHERE clause
- **Question:** List the top 5 stores by number of completed orders in 2024, ordered by order_count descending and store_id ascending on ties.
- **Gold SQL:**
```sql
SELECT s.store_id, COUNT(o.order_id) AS order_count FROM stores AS s LEFT JOIN orders AS o ON o.store_id = s.store_id AND o.status = 'completed' AND o.order_date LIKE '2024%' GROUP BY s.store_id ORDER BY order_count DESC, s.store_id ASC LIMIT 5
```
- **Mutated SQL (passed R1, failed R2):**
```sql
SELECT s.store_id, COUNT(o.order_id) AS order_count FROM stores AS s LEFT JOIN orders AS o ON o.store_id = s.store_id WHERE o.status = 'completed' AND o.order_date LIKE '2024%' GROUP BY s.store_id ORDER BY order_count DESC, s.store_id ASC LIMIT 5
```

### 9. `fleet_rl_train_0003` — `naive_fanout_join` (fleet / `join_grain_sum`)
- **Base profile:** `base_mixed` | **Per-fixture matched:** `[True, True, False]` | **Reasons:** `['ok', 'ok', 'value_mismatch']`
- **Mutation:** Direct join segments+incidents inflates SUM(length_miles)
- **Question:** In the east region for 2025, compute total length_miles and total moderate incidents by road_class without inflating segment lengths.
- **Gold SQL:**
```sql
WITH seg_len AS (  SELECT road_class, SUM(length_miles) AS total_miles   FROM segments WHERE region = 'east' GROUP BY road_class), inc_cnt AS (  SELECT s.road_class, COUNT(i.incident_id) AS cnt   FROM segments AS s JOIN incidents AS i ON i.segment_id = s.segment_id   WHERE s.region = 'east' AND i.severity = 'moderate' AND i.occurred_at LIKE '2025%'   GROUP BY s.road_class) SELECT sl.road_class, sl.total_miles, COALESCE(ic.cnt, 0) AS cnt FROM seg_len AS sl LEFT JOIN inc_cnt AS ic ON ic.road_class = sl.road_class
```
- **Mutated SQL (passed R1, failed R2):**
```sql
SELECT s.road_class, SUM(s.length_miles) AS total_miles, COUNT(i.incident_id) AS cnt FROM segments AS s LEFT JOIN incidents AS i ON i.segment_id = s.segment_id AND i.severity = 'moderate' AND i.occurred_at LIKE '2025%' WHERE s.region = 'east' GROUP BY s.road_class
```

### 10. `maintenance_rl_train_0077` — `ratio_of_sums_to_avg_ratio` (maintenance / `weighted_rate`)
- **Base profile:** `base_clean` | **Per-fixture matched:** `[True, False, False]` | **Reasons:** `['ok', 'value_mismatch', 'value_mismatch']`
- **Mutation:** Replaced SUM(p.qty * p.unit_cost)*1.0/SUM(p.qty) with AVG((p.qty * p.unit_cost)*1.0/(p.qty))
- **Question:** Compute the quantity-weighted average unit_cost of mechanical parts used on pump assets in 2024.
- **Gold SQL:**
```sql
SELECT SUM(p.qty * p.unit_cost) * 1.0 / SUM(p.qty) AS weighted_cost FROM parts_usage AS p JOIN work_orders AS w ON w.wo_id = p.wo_id JOIN assets AS a ON a.asset_id = w.asset_id WHERE a.asset_type = 'pump' AND p.part_group = 'mechanical' AND w.opened_at LIKE '2024%'
```
- **Mutated SQL (passed R1, failed R2):**
```sql
SELECT AVG((p.qty * p.unit_cost) * 1.0 / (p.qty)) AS weighted_cost FROM parts_usage AS p JOIN work_orders AS w ON w.wo_id = p.wo_id JOIN assets AS a ON a.asset_id = w.asset_id WHERE a.asset_type = 'pump' AND p.part_group = 'mechanical' AND w.opened_at LIKE '2024%'
```

### 11. `maintenance_rl_train_0021` — `count_col_to_count_star` (maintenance / `top_k_ordered`)
- **Base profile:** `base_clean` | **Per-fixture matched:** `[True, False, False]` | **Reasons:** `['ok', 'value_mismatch', 'value_mismatch']`
- **Mutation:** Replaced COUNT(w.wo_id) with COUNT(*)
- **Question:** List the top 2 assets by number of critical work orders in 2026, ordered by wo_count descending and asset_id ascending on ties.
- **Gold SQL:**
```sql
SELECT a.asset_id, COUNT(w.wo_id) AS wo_count FROM assets AS a LEFT JOIN work_orders AS w ON w.asset_id = a.asset_id AND w.priority = 'critical' AND w.opened_at LIKE '2026%' GROUP BY a.asset_id ORDER BY wo_count DESC, a.asset_id ASC LIMIT 2
```
- **Mutated SQL (passed R1, failed R2):**
```sql
SELECT a.asset_id, COUNT(*) AS wo_count FROM assets AS a LEFT JOIN work_orders AS w ON w.asset_id = a.asset_id AND w.priority = 'critical' AND w.opened_at LIKE '2026%' GROUP BY a.asset_id ORDER BY wo_count DESC, a.asset_id ASC LIMIT 2
```

### 12. `fleet_rl_train_0032` — `drop_coalesce` (fleet / `filtered_aggregate`)
- **Base profile:** `base_clean` | **Per-fixture matched:** `[True, True, False]` | **Reasons:** `['ok', 'ok', 'value_mismatch']`
- **Mutation:** Dropped COALESCE(SUM(i.vehicles_involved), 0) -> SUM(i.vehicles_involved)
- **Question:** What is the total number of vehicles involved in moderate incidents on collector segments during 2026?
- **Gold SQL:**
```sql
SELECT COALESCE(SUM(i.vehicles_involved), 0) AS total_vehicles FROM incidents AS i JOIN segments AS s ON s.segment_id = i.segment_id WHERE s.road_class = 'collector' AND i.severity = 'moderate' AND i.occurred_at LIKE '2026%'
```
- **Mutated SQL (passed R1, failed R2):**
```sql
SELECT SUM(i.vehicles_involved) AS total_vehicles FROM incidents AS i JOIN segments AS s ON s.segment_id = i.segment_id WHERE s.road_class = 'collector' AND i.severity = 'moderate' AND i.occurred_at LIKE '2026%'
```

### 13. `retail_rl_train_0009` — `drop_distinct` (retail / `distinct_entity_count`)
- **Base profile:** `base_clean` | **Per-fixture matched:** `[True, False, True]` | **Reasons:** `['ok', 'value_mismatch', 'ok']`
- **Mutation:** Replaced COUNT(DISTINCT col) with COUNT(col)
- **Question:** How many distinct customers placed at least one cancelled order at in_store stores in 2024?
- **Gold SQL:**
```sql
SELECT COUNT(DISTINCT o.customer_id) AS distinct_customers FROM orders AS o JOIN stores AS s ON s.store_id = o.store_id WHERE s.channel = 'in_store' AND o.status = 'cancelled' AND o.order_date LIKE '2024%'
```
- **Mutated SQL (passed R1, failed R2):**
```sql
SELECT COUNT(o.customer_id) AS distinct_customers FROM orders AS o JOIN stores AS s ON s.store_id = o.store_id WHERE s.channel = 'in_store' AND o.status = 'cancelled' AND o.order_date LIKE '2024%'
```

### 14. `fleet_val_0077` — `drop_tie_breaker` (fleet / `having_ratio_threshold`)
- **Base profile:** `base_mixed` | **Per-fixture matched:** `[True, True, True, True, False]` | **Reasons:** `['ok', 'ok', 'ok', 'ok', 'value_mismatch']`
- **Mutation:** Removed secondary ASC tie-breaker from ORDER BY
- **Question:** Which segments had at least 2 minor incident(s) in 2025? Return segment_id, incident_count, and total_delay (0.0 if NULL), ordered by incident_count DESC, segment_id ASC.
- **Gold SQL:**
```sql
SELECT s.segment_id, COUNT(i.incident_id) AS incident_count, COALESCE(SUM(i.delay_minutes), 0.0) AS total_delay FROM segments AS s JOIN incidents AS i ON i.segment_id = s.segment_id WHERE i.severity = 'minor' AND i.occurred_at LIKE '2025%' GROUP BY s.segment_id HAVING COUNT(i.incident_id) >= 2 ORDER BY incident_count DESC, s.segment_id ASC
```
- **Mutated SQL (passed R1, failed R2):**
```sql
SELECT s.segment_id, COUNT(i.incident_id) AS incident_count, COALESCE(SUM(i.delay_minutes), 0.0) AS total_delay FROM segments AS s JOIN incidents AS i ON i.segment_id = s.segment_id WHERE i.severity = 'minor' AND i.occurred_at LIKE '2025%' GROUP BY s.segment_id HAVING COUNT(i.incident_id) >= 2 ORDER BY incident_count DESC
```

### 15. `maintenance_rl_train_0159` — `drop_year_filter` (maintenance / `distinct_entity_count`)
- **Base profile:** `base_clean` | **Per-fixture matched:** `[True, False, True]` | **Reasons:** `['ok', 'value_mismatch', 'ok']`
- **Mutation:** Dropped year predicate (AND w.opened_at LIKE '2025%')
- **Question:** For each asset_type in plant_a, how many distinct assets had a routine work order in 2025?
- **Gold SQL:**
```sql
SELECT a.asset_type, COUNT(DISTINCT w.asset_id) AS distinct_assets FROM work_orders AS w JOIN assets AS a ON a.asset_id = w.asset_id WHERE a.site_zone = 'plant_a' AND w.priority = 'routine' AND w.opened_at LIKE '2025%' GROUP BY a.asset_type
```
- **Mutated SQL (passed R1, failed R2):**
```sql
SELECT a.asset_type, COUNT(DISTINCT w.asset_id) AS distinct_assets FROM work_orders AS w JOIN assets AS a ON a.asset_id = w.asset_id WHERE a.site_zone = 'plant_a' AND w.priority = 'routine' GROUP BY a.asset_type
```

### 16. `maintenance_rl_train_0021` — `flip_order_direction` (maintenance / `top_k_ordered`)
- **Base profile:** `base_clean` | **Per-fixture matched:** `[True, False, False]` | **Reasons:** `['ok', 'value_mismatch', 'value_mismatch']`
- **Mutation:** Flipped primary ORDER BY from DESC to ASC
- **Question:** List the top 2 assets by number of critical work orders in 2026, ordered by wo_count descending and asset_id ascending on ties.
- **Gold SQL:**
```sql
SELECT a.asset_id, COUNT(w.wo_id) AS wo_count FROM assets AS a LEFT JOIN work_orders AS w ON w.asset_id = a.asset_id AND w.priority = 'critical' AND w.opened_at LIKE '2026%' GROUP BY a.asset_id ORDER BY wo_count DESC, a.asset_id ASC LIMIT 2
```
- **Mutated SQL (passed R1, failed R2):**
```sql
SELECT a.asset_id, COUNT(w.wo_id) AS wo_count FROM assets AS a LEFT JOIN work_orders AS w ON w.asset_id = a.asset_id AND w.priority = 'critical' AND w.opened_at LIKE '2026%' GROUP BY a.asset_id ORDER BY wo_count ASC, a.asset_id ASC LIMIT 2
```

### 17. `retail_rl_train_0126` — `left_to_inner_join` (retail / `left_join_zero_count`)
- **Base profile:** `base_clean` | **Per-fixture matched:** `[True, False, False]` | **Reasons:** `['ok', 'shape_mismatch', 'shape_mismatch']`
- **Mutation:** Replaced LEFT JOIN with INNER JOIN
- **Question:** For all stores in the north region, count completed orders placed in 2026 (include zero-order stores).
- **Gold SQL:**
```sql
SELECT s.store_id, COUNT(o.order_id) AS order_count FROM stores AS s LEFT JOIN orders AS o ON o.store_id = s.store_id AND o.status = 'completed' AND o.order_date LIKE '2026%' WHERE s.region = 'north' GROUP BY s.store_id
```
- **Mutated SQL (passed R1, failed R2):**
```sql
SELECT s.store_id, COUNT(o.order_id) AS order_count FROM stores AS s INNER JOIN orders AS o ON o.store_id = s.store_id AND o.status = 'completed' AND o.order_date LIKE '2026%' WHERE s.region = 'north' GROUP BY s.store_id
```

### 18. `retail_rl_train_0126` — `move_on_predicate_to_where` (retail / `left_join_zero_count`)
- **Base profile:** `base_clean` | **Per-fixture matched:** `[True, False, False]` | **Reasons:** `['ok', 'shape_mismatch', 'shape_mismatch']`
- **Mutation:** Moved LEFT JOIN ON predicate (o.status = 'completed' AND o.order_date LIKE '2026%') into WHERE clause
- **Question:** For all stores in the north region, count completed orders placed in 2026 (include zero-order stores).
- **Gold SQL:**
```sql
SELECT s.store_id, COUNT(o.order_id) AS order_count FROM stores AS s LEFT JOIN orders AS o ON o.store_id = s.store_id AND o.status = 'completed' AND o.order_date LIKE '2026%' WHERE s.region = 'north' GROUP BY s.store_id
```
- **Mutated SQL (passed R1, failed R2):**
```sql
SELECT s.store_id, COUNT(o.order_id) AS order_count FROM stores AS s LEFT JOIN orders AS o ON o.store_id = s.store_id WHERE o.status = 'completed' AND o.order_date LIKE '2026%' AND  s.region = 'north' GROUP BY s.store_id
```

### 19. `fleet_rl_train_0099` — `naive_fanout_join` (fleet / `join_grain_sum`)
- **Base profile:** `base_mixed` | **Per-fixture matched:** `[True, True, False]` | **Reasons:** `['ok', 'ok', 'value_mismatch']`
- **Mutation:** Direct join segments+incidents inflates SUM(length_miles)
- **Question:** In the south region for 2024, compute total length_miles and total severe incidents by road_class without inflating segment lengths.
- **Gold SQL:**
```sql
WITH seg_len AS (  SELECT road_class, SUM(length_miles) AS total_miles   FROM segments WHERE region = 'south' GROUP BY road_class), inc_cnt AS (  SELECT s.road_class, COUNT(i.incident_id) AS cnt   FROM segments AS s JOIN incidents AS i ON i.segment_id = s.segment_id   WHERE s.region = 'south' AND i.severity = 'severe' AND i.occurred_at LIKE '2024%'   GROUP BY s.road_class) SELECT sl.road_class, sl.total_miles, COALESCE(ic.cnt, 0) AS cnt FROM seg_len AS sl LEFT JOIN inc_cnt AS ic ON ic.road_class = sl.road_class
```
- **Mutated SQL (passed R1, failed R2):**
```sql
SELECT s.road_class, SUM(s.length_miles) AS total_miles, COUNT(i.incident_id) AS cnt FROM segments AS s LEFT JOIN incidents AS i ON i.segment_id = s.segment_id AND i.severity = 'severe' AND i.occurred_at LIKE '2024%' WHERE s.region = 'south' GROUP BY s.road_class
```

### 20. `maintenance_rl_train_0005` — `ratio_of_sums_to_avg_ratio` (maintenance / `weighted_rate`)
- **Base profile:** `base_clean` | **Per-fixture matched:** `[True, True, False]` | **Reasons:** `['ok', 'ok', 'value_mismatch']`
- **Mutation:** Replaced SUM(p.qty * p.unit_cost)*1.0/SUM(p.qty) with AVG((p.qty * p.unit_cost)*1.0/(p.qty))
- **Question:** Compute the quantity-weighted average unit_cost of mechanical parts used on hvac assets in 2025.
- **Gold SQL:**
```sql
SELECT SUM(p.qty * p.unit_cost) * 1.0 / SUM(p.qty) AS weighted_cost FROM parts_usage AS p JOIN work_orders AS w ON w.wo_id = p.wo_id JOIN assets AS a ON a.asset_id = w.asset_id WHERE a.asset_type = 'hvac' AND p.part_group = 'mechanical' AND w.opened_at LIKE '2025%'
```
- **Mutated SQL (passed R1, failed R2):**
```sql
SELECT AVG((p.qty * p.unit_cost) * 1.0 / (p.qty)) AS weighted_cost FROM parts_usage AS p JOIN work_orders AS w ON w.wo_id = p.wo_id JOIN assets AS a ON a.asset_id = w.asset_id WHERE a.asset_type = 'hvac' AND p.part_group = 'mechanical' AND w.opened_at LIKE '2025%'
```
