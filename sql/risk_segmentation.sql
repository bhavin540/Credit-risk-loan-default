-- Credit Risk Analysis: SQL for high-risk borrower segmentation
-- Works on the loans_clean table (load data/loans_clean.csv into your DB)

-- 1. Default rate by credit score band (CASE + aggregation)
SELECT
    CASE
        WHEN credit_score < 620 THEN 'Subprime'
        WHEN credit_score < 680 THEN 'Near-prime'
        WHEN credit_score < 740 THEN 'Prime'
        ELSE 'Super-prime'
    END AS credit_band,
    COUNT(*)                          AS loans,
    ROUND(AVG(default), 3)            AS default_rate,
    ROUND(AVG(interest_rate), 2)      AS avg_interest_rate
FROM loans_clean
GROUP BY 1
ORDER BY default_rate DESC;

-- 2. High-risk segments: joint income x DTI grid
SELECT
    CASE WHEN annual_income < 40000 THEN '<40K'
         WHEN annual_income < 75000 THEN '40-75K'
         WHEN annual_income < 120000 THEN '75-120K'
         ELSE '120K+' END             AS income_band,
    CASE WHEN dti < 15 THEN 'Low DTI'
         WHEN dti < 30 THEN 'Mid DTI'
         ELSE 'High DTI' END          AS dti_band,
    COUNT(*)                          AS loans,
    ROUND(AVG(default), 3)            AS default_rate
FROM loans_clean
GROUP BY 1, 2
HAVING COUNT(*) > 100
ORDER BY default_rate DESC;

-- 3. Window function: rank purposes by default rate within each home-ownership group
SELECT *
FROM (
    SELECT
        home_ownership,
        purpose,
        COUNT(*)                                              AS loans,
        ROUND(AVG(default), 3)                                AS default_rate,
        RANK() OVER (PARTITION BY home_ownership
                     ORDER BY AVG(default) DESC)              AS risk_rank
    FROM loans_clean
    GROUP BY home_ownership, purpose
) ranked
WHERE risk_rank <= 3;

-- 4. CTE: flag borrowers riskier than their credit-band average
WITH band_avg AS (
    SELECT
        CASE WHEN credit_score < 620 THEN 'Subprime'
             WHEN credit_score < 680 THEN 'Near-prime'
             WHEN credit_score < 740 THEN 'Prime'
             ELSE 'Super-prime' END AS credit_band,
        AVG(dti) AS avg_dti
    FROM loans_clean
    GROUP BY 1
)
SELECT l.loan_id, l.credit_score, l.dti, b.avg_dti,
       ROUND(l.dti - b.avg_dti, 2) AS dti_above_band_avg
FROM loans_clean l
JOIN band_avg b
  ON b.credit_band = CASE WHEN l.credit_score < 620 THEN 'Subprime'
                          WHEN l.credit_score < 680 THEN 'Near-prime'
                          WHEN l.credit_score < 740 THEN 'Prime'
                          ELSE 'Super-prime' END
WHERE l.dti > b.avg_dti + 10
ORDER BY dti_above_band_avg DESC
LIMIT 50;

-- 5. Running default count by loan size decile (window + NTILE)
SELECT
    NTILE(10) OVER (ORDER BY loan_amount)  AS loan_size_decile,
    COUNT(*)                               AS loans,
    SUM(default)                           AS defaults,
    ROUND(AVG(default), 3)                 AS default_rate
FROM loans_clean
GROUP BY 1
ORDER BY 1;
