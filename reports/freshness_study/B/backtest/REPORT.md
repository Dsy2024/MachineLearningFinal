# Conservative walk-forward research

All 3 outer folds and 50 target stocks are included. Models train on Top100, using only labels passing availability cutoff. Hyperparameters use an earlier 60-day inner split. Daily/cumulative scores follow the official linear return objective. The inner_selected policy chooses the deployable recipe using only inner data. Outer leaderboard winners are descriptive.

         model     score  mean_daily_score  cumulative_score  accuracy  daily_std  daily_median  positive_day_ratio  worst_day  days  rows    ci_low  ci_high  auc
       elastic  0.000753          0.000753          0.514531  0.544773   0.007757      0.000197            0.515373  -0.037742   683 34150  0.000155 0.001258 None
      ensemble  0.000685          0.000685          0.467626  0.538624   0.007627      0.000441            0.524158  -0.038438   683 34150  0.000126 0.001164 None
         ridge  0.000564          0.000564          0.385327  0.534671   0.007528      0.000260            0.519766  -0.038438   683 34150 -0.000004 0.001016 None
 lgb_regressor  0.000529          0.000529          0.361404  0.530337   0.008016     -0.000017            0.497804  -0.038438   683 34150 -0.000093 0.000987 None
   always_down  0.000496          0.000496          0.339093  0.554788   0.008601      0.000116            0.509517  -0.051099   683 34150 -0.000130 0.000991 None
inner_selected  0.000308          0.000308          0.210515  0.515900   0.007899      0.000080            0.500732  -0.033157   683 34150 -0.000287 0.000841 None
     always_up -0.000496         -0.000496         -0.339093  0.445212   0.008601     -0.000116            0.490483  -0.045772   683 34150 -0.000991 0.000130 None

95% confidence intervals use moving blocks of 5 trading dates. Paired excess CIs compare always-down on identical dates. Historical publication times and adjusted-price vintages are absent; delays are assumptions, not proof of historical availability. Earlier work inspected these periods, so this report cannot establish independent future superiority. A positive average alone does not prove a stable edge. External data is disabled.
